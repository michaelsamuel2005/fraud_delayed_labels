"""
fetch_data.py — download the Capital One recruiting dataset (synthetic).

Source: https://github.com/CapitalOneRecruiting/DS  (transactions.zip, about 30 MB)
Writes data/transactions.txt (JSON lines, 786,363 transactions).

    python3 data/fetch_data.py
"""

import io
import os
import sys
import urllib.request
import zipfile

URL = "https://raw.githubusercontent.com/CapitalOneRecruiting/DS/master/transactions.zip"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "transactions.txt")


def main() -> int:
    if os.path.exists(OUT):
        print(f"{OUT} already exists")
        return 0
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL, timeout=120) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".txt"))
        with zf.open(name) as src, open(OUT, "wb") as dst:
            dst.write(src.read())
    n = sum(1 for _ in open(OUT, encoding="utf-8"))
    print(f"Wrote {OUT}: {n:,} rows")
    return 0 if n == 786_363 else 1


if __name__ == "__main__":
    sys.exit(main())
