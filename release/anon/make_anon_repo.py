#!/usr/bin/env python3
"""Assemble the anonymous copy of this repository for double-blind review (a separate folder).

    python release/anon/make_anon_repo.py <out-dir> --repo-url https://anonymous.4open.science/r/<id> \
        [--site <exported anonymous site dir>] [--site-url URL (default: the /w/<id> webview)]

Copies the package, tests, the reproduction configs and scripts (not the internal parity harness, not the
legacy folders), rewrites links, the model id and the author list to anonymous ones, optionally adds the
anonymous website as docs/, and fails if any identifying term remains (see ANON_TERMS).
"""
import argparse
import os
import re
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
COPY = ["src", "tests", "reproduce", "scripts", "assets", "pyproject.toml", "README.md", "LICENSE", ".gitignore"]
SKIP = re.compile(r"(__pycache__|\.egg-info|reproduce/parity|\.DS_Store|\.pyc$)")
TEXT_EXT = {".py", ".md", ".toml", ".yaml", ".yml", ".txt", ".cfg", ".json", ".sh", ".gitignore", ""}

ANON_TERMS = [
    r"Justus", r"\bJonas\b", r"Erker", r"Indraneil", r"\bPaul\b", r"Nishchay", r"Yadav", r"\bNils\b", r"Reimers",
    r"\bGoran\b", r"Glava", r"Iryna", r"Gurevych",
    r"\bUKP", r"UKPLab", r"Darmstadt", r"informatik\.tu", r"\bCohere\b", r"W(ü|u|ue)rzburg", r"WueNLP", r"CAIDAS",
    r"\bIIIT", r"Indraprastha", r"hessian\.?AI", r"erker\.ai", r"nils-reimers", r"berg-embed",
    r"\bJAIF\b", r"/pfss/", r"mlde_wsp", r"/mlde/", r"/Users/",
]


def _anonymize_bibtex_authors(text: str) -> str:
    """Replace every ``author = {...}`` field, matching nested braces such as ``Glava{\\v{s}}``."""
    out, i = [], 0
    for m in re.finditer(r"author\s*=\s*\{", text):
        if m.start() < i:
            continue
        depth, j = 1, m.end()
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        out.append(text[i:m.start()] + "author = {Anonymous}")
        i = j
    return "".join(out) + text[i:]


def rewrite(text: str, repo_url: str, site_url: str) -> str:
    reps = [
        # the anonymous copy is downloaded, not cloned (anonymous.4open.science is no git remote)
        ("pip install git+https://github.com/UKPLab/RecursiveDenseRetrieval\n",
         "pip install .    # in the downloaded repository\n"),
        ('pip install "recursive-dense-retrieval[eval] @ git+https://github.com/UKPLab/RecursiveDenseRetrieval"',
         'pip install ".[eval]"'),
        # the weights are not part of the anonymous copy
        ('  <a href="https://huggingface.co/UKPLab/RDR-8B">Model: UKPLab/RDR-8B</a> ·\n', ""),
        ("[UKPLab/RDR-8B](https://huggingface.co/UKPLab/RDR-8B) is fine-tuned",
         "RDR-8B (weights not included in this anonymized repository) is fine-tuned"),
        ('Model = "https://huggingface.co/UKPLab/RDR-8B"\n', ""),
        ("https://github.com/UKPLab/RecursiveDenseRetrieval", repo_url),
        ("https://ukplab.github.io/RecursiveDenseRetrieval/", site_url.rstrip("/") + "/"),
        ("https://ukplab.github.io/RecursiveDenseRetrieval", site_url.rstrip("/")),
        ("https://huggingface.co/UKPLab/RDR-8B", repo_url),
        ("UKPLab/RDR-8B", "RDR-8B"),
        ("UKPLab/RecursiveDenseRetrieval", "anonymous/RecursiveDenseRetrieval"),
    ]
    for a, b in reps:
        text = text.replace(a, b)
    # whole blocks, not blacked-out names: the README's citation section and the package's author list
    text = re.sub(r"## Citation\n[\s\S]*?(?=\n## )",
                  "## Citation\n\nThis repository accompanies an anonymous submission under double-blind review. "
                  "Citation information will be added after the review period.\n", text)
    text = re.sub(r"authors = \[[\s\S]*?\]\n", 'authors = [{ name = "Anonymous" }]\n', text, count=1)
    text = _anonymize_bibtex_authors(text)  # any other BibTeX entry
    text = re.sub(r"@misc\{erker2026rdr,", "@misc{rdr2026,", text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--repo-url", required=True)
    ap.add_argument("--site-url", default=None)
    ap.add_argument("--site", default=None, help="exported anonymous website (its docs/ folder)")
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    # anonymous.4open.science renders a repository's Pages folder under /w/<id>/, its files under /r/<id>/
    site_url = args.site_url or re.sub(r"anonymous\.4open\.science/r/", "anonymous.4open.science/w/", args.repo_url)
    if os.path.exists(out):
        for name in os.listdir(out):
            if name == ".git":
                continue  # keep the anonymous repo's own history
            p = os.path.join(out, name)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    os.makedirs(out, exist_ok=True)
    n = 0
    for item in COPY:
        src = os.path.join(ROOT, item)
        if not os.path.exists(src):
            continue
        for dp, _, fns in os.walk(src) if os.path.isdir(src) else [(os.path.dirname(src), [], [os.path.basename(src)])]:
            for fn in fns:
                sp = os.path.join(dp, fn)
                rel = os.path.relpath(sp, ROOT)
                if SKIP.search(rel):
                    continue
                dst = os.path.join(out, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if os.path.splitext(fn)[1] in TEXT_EXT:
                    s = open(sp, encoding="utf-8", errors="ignore").read()
                    open(dst, "w", encoding="utf-8").write(rewrite(s, args.repo_url, site_url))
                else:
                    shutil.copy2(sp, dst)
                n += 1
    if args.site:
        shutil.copytree(args.site, os.path.join(out, "docs"), dirs_exist_ok=True)
    pat = re.compile("|".join(ANON_TERMS), re.I)
    hits = []
    for dp, _, fns in os.walk(out):
        if "/.git" in dp or dp.endswith(".git"):
            continue
        for fn in fns:
            p = os.path.join(dp, fn)
            if "/docs/" in p:
                continue  # the site is checked by check_anon.py
            try:
                s = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            for m in pat.finditer(s):
                hits.append((os.path.relpath(p, out), s[max(0, m.start() - 40): m.end() + 40].replace("\n", " ")))
    print(f"[anon-repo] {out}: {n} files copied" + (" + site" if args.site else ""))
    for rel, ctx in hits[:30]:
        print(f"[anon-repo] HIT {rel}: …{ctx}…")
    print("[anon-repo] PASS" if not hits else f"[anon-repo] FAIL ({len(hits)} hits)")
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
