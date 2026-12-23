# Architecture

The SDK accepts a model already in the Python process. The module walker builds a hierarchy and identifies repeated groups. A trace records calls, shapes and dtypes with temporary hooks. Evaluation runs without gradients. Validation copies the training objects together, preserving ordinary optimizer bindings, then attaches stage results and affected module paths.

The file CLI starts a bounded worker for trusted imports and construction. It uses the same result schema. The live server watches source changes, discards obsolete work and sends revisions to the React viewer over a loopback WebSocket. Failed revisions can retain the last good model.

The viewer build produces live assets and one offline HTML template. The SDK embeds escaped report JSON into that template. Notebook delivery selects a file, download or explicitly configured proxy. The proxy serves one immutable report with an expiring random path. Authentication comes from the configured Jupyter server.

Python models in src/neuratrace/schema.py define the report contract. scripts/gen_types.py generates the TypeScript types and JSON schema. The release build checks that viewer assets exist and packages them in both distributions.
