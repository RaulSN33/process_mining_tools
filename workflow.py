#%%

import pandas as pd

df = pd.DataFrame({
    "case_id": [
        "REQ-001", "REQ-001", "REQ-001",
        "REQ-002", "REQ-002", "REQ-002",
        "REQ-003", "REQ-003"
    ],
    "activity": [
        "Created", "Reviewed", "Approved",
        "Created", "Reviewed", "Rejected",
        "Created", "Approved"
    ],
    "timestamp": [
        "2026-11-01 08:00:00",
        "2026-11-01 10:00:00",
        "2026-11-02 09:00:00",
        "2026-11-03 08:30:00",
        "2026-11-03 11:00:00",
        "2026-11-04 14:00:00",
        "2026-11-05 09:00:00",
        "2026-11-05 12:00:00"
    ]
})

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

df = (
    df.dropna(subset=["case_id", "activity", "timestamp"])
      .sort_values(["case_id", "timestamp"])
      .reset_index(drop=True)
)

#%%

record_event_df = pd.DataFrame()

record_event_df["case_id"] = df["case_id"].copy()
record_event_df["timestamp"] = df["timestamp"].copy()
record_event_df["activity"] = df["activity"].copy()

record_event_df["next_activity"] = (
    df.groupby("case_id")["activity"]
      .shift(-1)
)

record_event_df["next_timestamp"] = (
    df.groupby("case_id")["timestamp"]
      .shift(-1)
)

record_event_df["transition_duration"] = (
    record_event_df["next_timestamp"] - record_event_df["timestamp"]
)

record_event_df["transition_hours"] = (
    record_event_df["transition_duration"].dt.total_seconds() / 3600
)

# %%

transitions = record_event_df.dropna(subset=["next_activity"]).copy()

edges = (
    transitions
    .groupby(["activity", "next_activity"], as_index=False)
    .agg(
        frequency=("case_id", "size"),
        distinct_cases=("case_id", "nunique"),
        avg_hours=("transition_hours", "mean"),
        median_hours=("transition_hours", "median")
    )
    .rename(columns={
        "activity": "source",
        "next_activity": "target"
    })
)

print(edges)


# %%

start_activities = (
    record_event_df.groupby("case_id", as_index=False)
      .first()[["case_id", "activity", "timestamp"]]
      .rename(columns={
          "activity": "start_activity",
          "timestamp": "start_timestamp"
      })
)

end_activities = (
    record_event_df.groupby("case_id", as_index=False)
      .last()[["case_id", "activity", "timestamp"]]
      .rename(columns={
          "activity": "end_activity",
          "timestamp": "end_timestamp"
      })
)

# %%

case_summary = (
    df.groupby("case_id")
      .agg(
          start_time=("timestamp", "min"),
          end_time=("timestamp", "max"),
          number_of_events=("activity", "size"),
          distinct_activities=("activity", "nunique")
      )
      .reset_index()
)

case_summary["case_duration_hours"] = (
    case_summary["end_time"] - case_summary["start_time"]
).dt.total_seconds() / 3600

# %%

import pandas as pd


def create_process_map_data(
    df,
    case_col,
    activity_col,
    timestamp_col
):
    event_log = df[
        [case_col, activity_col, timestamp_col]
    ].copy()

    event_log[timestamp_col] = pd.to_datetime(
        event_log[timestamp_col],
        errors="coerce"
    )

    event_log = (
        event_log
        .dropna(
            subset=[
                case_col,
                activity_col,
                timestamp_col
            ]
        )
        .sort_values([case_col, timestamp_col])
        .reset_index(drop=True)
    )

    # Position of each event inside its case
    event_log["event_position"] = (
        event_log.groupby(case_col).cumcount() + 1
    )

    # Next event
    event_log["next_activity"] = (
        event_log.groupby(case_col)[activity_col]
                 .shift(-1)
    )

    event_log["next_timestamp"] = (
        event_log.groupby(case_col)[timestamp_col]
                 .shift(-1)
    )

    # Time between consecutive events
    event_log["transition_seconds"] = (
        event_log["next_timestamp"] -
        event_log[timestamp_col]
    ).dt.total_seconds()

    event_log["transition_hours"] = (
        event_log["transition_seconds"] / 3600
    )

    # Directly follows relationships
    transitions = event_log.dropna(
        subset=["next_activity"]
    ).copy()

    edges = (
        transitions
        .groupby(
            [activity_col, "next_activity"],
            as_index=False
        )
        .agg(
            frequency=(case_col, "size"),
            distinct_cases=(case_col, "nunique"),
            avg_hours=("transition_hours", "mean"),
            median_hours=("transition_hours", "median")
        )
        .rename(columns={
            activity_col: "source",
            "next_activity": "target"
        })
    )

    # First activity per case
    starts = (
        event_log.groupby(case_col, as_index=False)
                 .first()
                 [[case_col, activity_col, timestamp_col]]
                 .rename(columns={
                     activity_col: "start_activity",
                     timestamp_col: "start_timestamp"
                 })
    )

    # Last activity per case
    ends = (
        event_log.groupby(case_col, as_index=False)
                 .last()
                 [[case_col, activity_col, timestamp_col]]
                 .rename(columns={
                     activity_col: "end_activity",
                     timestamp_col: "end_timestamp"
                 })
    )

    # Case-level statistics
    cases = (
        event_log.groupby(case_col)
                 .agg(
                     start_time=(timestamp_col, "min"),
                     end_time=(timestamp_col, "max"),
                     number_of_events=(activity_col, "size"),
                     distinct_activities=(activity_col, "nunique")
                 )
                 .reset_index()
    )

    cases["case_duration_hours"] = (
        cases["end_time"] - cases["start_time"]
    ).dt.total_seconds() / 3600

    event_starts = starts["start_activity"].value_counts()
    event_ends = ends["end_activity"].value_counts()
    
    summary_start = pd.DataFrame(
        {
            "source" : (event_starts.shape[0]) * ["Start"],
            "target" : event_starts.index,
            "frequency" : event_starts.values,
            "distinct_cases" : event_starts.values,
            "avg_hours" : [0] * event_starts.shape[0],
            "median_hours" : [0] * event_starts.shape[0],
        }
    )
    summary_ends = pd.DataFrame(
        {
            "source" : (event_ends.shape[0]) * ["End"],
            "target" : event_ends.index,
            "frequency" : event_ends.values,
            "distinct_cases" : event_ends.values,
            "avg_hours" : [0] * event_ends.shape[0],
            "median_hours" : [0] * event_ends.shape[0],
        }
    )

    
    edges = pd.concat(
        [
            summary_start,
            edges,
            summary_ends
        ],
        axis = 0
    )
    return {
        "event_log": event_log,
        "transitions": transitions,
        "edges": edges,
        "starts": starts,
        "ends": ends,
        "cases": cases
    }



import networkx as nx
import matplotlib.pyplot as plt


def plot_process_map(edges):
    graph = nx.DiGraph()

    for _, row in edges.iterrows():
        graph.add_edge(
            row["source"],
            row["target"],
            frequency=row["frequency"],
            avg_hours=row["avg_hours"]
        )

    positions = nx.spring_layout(
        graph,
        seed=42,
        k=2
    )

    frequencies = [
        graph[u][v]["frequency"]
        for u, v in graph.edges()
    ]

    max_frequency = max(frequencies) if frequencies else 1

    edge_widths = [
        1 + 5 * frequency / max_frequency
        for frequency in frequencies
    ]

    plt.figure(figsize=(14, 9))

    nx.draw_networkx_nodes(
        graph,
        positions,
        node_size=3500,
        node_color="#D9EAF7",
        edgecolors="#2F5597",
        linewidths=1.5
    )

    nx.draw_networkx_labels(
        graph,
        positions,
        font_size=9,
        font_weight="bold"
    )

    nx.draw_networkx_edges(
        graph,
        positions,
        width=edge_widths,
        edge_color="#7F8C8D",
        arrows=True,
        arrowsize=20,
        connectionstyle="arc3,rad=0.08"
    )

    edge_labels = {
        (u, v): (
            f"Cases: {data['frequency']}\n"
            f"Avg: {data['avg_hours']:.1f} h"
        )
        for u, v, data in graph.edges(data=True)
    }

    nx.draw_networkx_edge_labels(
        graph,
        positions,
        edge_labels=edge_labels,
        font_size=8,
        label_pos=0.5
    )

    plt.title(
        "Process Map: Directly-Follows Relationships",
        fontsize=14
    )

    plt.axis("off")
    plt.tight_layout()
    plt.show()


#%%

process_data = create_process_map_data(
    df=df,
    case_col="case_id",
    activity_col="activity",
    timestamp_col="timestamp"
)

edges = process_data["edges"]
cases = process_data["cases"]


#%%


plot_process_map(process_data["edges"])

#%%


test_data = pd.read_excel(
    "your_file.xlsx",
    # nrows=100,
    # nrows=100_000,
    # parse_dates="ANGELEGT_AM"
    
)

# test_data["ANGELEGT_AM"] = pd.to_datetime(
#     test_data["ANGELEGT_AM"],
#     format = ""
# )

#%%

test_workflow =  create_process_map_data(
    df=test_data[test_data["ORGU_ID"] == 100],
    # df=test_data[test_data["ORGU_ID"] == 500],
    case_col="case_col_id",
    activity_col="steps_col",
    timestamp_col="date_col"
)

event_log = test_workflow["event_log"]
edges = test_workflow["edges"]
ends = test_workflow["ends"]
cases = test_workflow["cases"]
starts = test_workflow["starts"]


#%%

# plot_process_map(edges)
