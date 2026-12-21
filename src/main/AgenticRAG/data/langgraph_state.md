# LangGraph State

State is the shared data structure passed between
nodes in a LangGraph application.

It is commonly defined using TypedDict.

Each node receives the current state and returns
updates to the state.

Reducers determine how updates are merged.
