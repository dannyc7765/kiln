"""Download the WikiText-2 raw test split to data/wikitext2-test.txt."""
import io
import pathlib
import urllib.request

import pyarrow.parquet as pq

URL = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
       "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet")
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "wikitext2-test.txt"

if not OUT.exists():
    rows = pq.read_table(io.BytesIO(urllib.request.urlopen(URL).read()))["text"].to_pylist()
    OUT.parent.mkdir(exist_ok=True)
    # The usual convention for this benchmark: lines joined by blank lines.
    OUT.write_text("\n\n".join(rows), encoding="utf-8", newline="\n")
print(OUT, OUT.stat().st_size, "bytes")
