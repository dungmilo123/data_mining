"""Pinned Hugging Face Hub revisions (commit SHAs) of the public pretrained models loaded by name.

embed.py and finetune.py download every model listed here at this revision from https://huggingface.co/<name>,
so a fresh clone fetches the same weights the recorded caches were built from (each revision was the model's
main branch during the 2026-11/12 runs; none of these repositories changed after 2026-06). A name not listed
here, such as a local model folder, loads as given. Scripts that fetch other models pin them themselves
(scripts/embed_specter2_adapters.py; _submited_container/khoalemodel_pair_l2/encode.py, train_*.py).
"""
REVISIONS = {
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "sentence-transformers/all-mpnet-base-v2": "e8c3b32edf5434bc2275fc9bab85f82640a19130",
    "sentence-transformers/allenai-specter": "2c68eeca61259b2dd70c3f2628219f925df7031a",
    "BAAI/bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "BAAI/bge-base-en-v1.5": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
    "BAAI/bge-large-en-v1.5": "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    "intfloat/e5-large-v2": "f169b11e22de13617baa190a028a32f3493550b6",
}
