import re

HEADING_PATTERNS = [
    r"(?im)^\s*limitations?\b.*$",
    r"(?im)^\s*future work\b.*$",
    r"(?im)^\s*further research\b.*$",
    r"(?im)^\s*limitations and future work\b.*$",
]

def extract_by_heading(full_text):
    lines = full_text.splitlines()
    matches = []
    for i, line in enumerate(lines):
        for pat in HEADING_PATTERNS:
            if re.search(pat, line):
                snippet = []
                for j in range(i+1, min(i+1+40, len(lines))):
                    if re.match(r'^[A-Z][A-Za-z0-9 \-:]{1,60}$', lines[j].strip()) and len(lines[j].strip())<120:
                        break
                    snippet.append(lines[j])
                text = "\n".join(snippet).strip()
                if text:
                    matches.append(text)
    return matches
