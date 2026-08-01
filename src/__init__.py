"""FLUX.1-dev serverless worker.

`app` is the worker: it builds the pipeline at import and serves requests.
`model` only runs at build time, to download and verify the weights that get
baked into the image.
"""
