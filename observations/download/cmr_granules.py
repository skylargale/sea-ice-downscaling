"""List NSIDC granule download URLs from NASA CMR (paginated with CMR-Search-After).

usage: python cmr_granules.py SHORT_NAME VERSION [bbox W,S,E,N] > urls.txt
Prints one https URL per line (data files only), and a size/count summary to stderr.
is2sitdat4_full_urls.txt (the exact IS2SITDAT4 v1 granules used in the paper: the full-resolution files, not *_sm.nc, of every
granule crossing the model domain) came from a listing made with this script; use it to list granules for another region.
"""
import sys
import requests

short_name, version = sys.argv[1], sys.argv[2]
bbox = sys.argv[3] if len(sys.argv) > 3 else None
params = {"short_name": short_name, "version": version, "page_size": 2000}
if bbox:
    params["bounding_box"] = bbox
headers, urls, total_mb = {}, [], 0.0
while True:
    r = requests.get("https://cmr.earthdata.nasa.gov/search/granules.json", params=params, headers=headers, timeout=120)
    r.raise_for_status()
    entries = r.json()["feed"]["entry"]
    for g in entries:
        total_mb += float(g.get("granule_size", 0) or 0)
        for link in g["links"]:
            h = link["href"]
            if h.startswith("https") and h.endswith((".nc", ".h5")) and "s3credentials" not in h:
                urls.append(h)
    if "CMR-Search-After" not in r.headers or not entries:
        break
    headers["CMR-Search-After"] = r.headers["CMR-Search-After"]
urls = sorted(set(urls))
print("\n".join(urls))
print(f"{short_name} v{version}: {len(urls)} files, ~{total_mb/1024:.1f} GB (granule_size sum)", file=sys.stderr)
