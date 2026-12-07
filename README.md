# process_mining_tools

Using the function

```python
test_workflow =  create_process_map_data(
    df=df,
    case_col="ID",
    activity_col="steps",
    timestamp_col="date"
)

edges = test_workflow["edges"]

edges.to_clipboard()
```

You can paste the table to any LLM and ask him to do a mermaid graph of the process

Like the following

![Alt text](example-graph.png "Title")


Next steps are for the code to provide a cleaner graph