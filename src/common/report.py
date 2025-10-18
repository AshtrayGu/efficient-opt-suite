
import os, csv
from tabulate import tabulate

def write_csv(path, rows, headers=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        if headers: w.writerow(headers)
        for r in rows: w.writerow(r)

def write_md_table(path, headers, rows, title=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table = tabulate(rows, headers=headers, tablefmt='github')
    with open(path, 'w') as f:
        if title: f.write(f"# {title}\n\n")
        f.write(table+"\n")
