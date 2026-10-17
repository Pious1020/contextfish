"""Cheap task/source features. No candidate IDs, positions, qrels or outcomes."""
from __future__ import annotations

from collections import Counter
import math
import re

VERSION = 'source-lexical-structural-v1'
STOP = set('a an the this that these those i we it is are was were be been being to of and or in on for from with as at by not can should would could have has had do does if then when but so my your you please code issue bug'.split())
FEATURES = ['bm25_body', 'bm25_path', 'bm25_header', 'bm25_code_anchors',
            'bm25_body_fraction_of_max', 'bm25_body_gap_from_max',
            'task_coverage', 'query_coverage', 'path_task_coverage', 'header_task_coverage',
            'anchor_coverage', 'rare_task_coverage', 'weighted_task_coverage',
            'word_cosine', 'idf_cosine', 'path_cosine', 'header_cosine',
            'body_log_words', 'body_log_chars', 'body_log_lines', 'path_log_words',
            'delivered_log_tokens', 'budget_fit', 'teacher_view_clipped',
            'function_count', 'class_count', 'return_count', 'raise_count', 'assert_count',
            'call_count', 'literal_overlap', 'task_log_words', 'query_log_words',
            'is_test', 'is_doc', 'is_init', 'task_requests_test', 'task_error_trace',
            'exact_name_mentioned', 'identifier_task_coverage', 'path_in_task']


def words(text):
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    return [w.lower() for w in re.findall(r'[A-Za-z_][A-Za-z0-9_]*|\d+', text)]


def lex(text):
    return [w for w in words(text) if w not in STOP and len(w) > 1]


def clip(text):
    return text if len(text) <= 6000 else text[:3000] + '\n...[truncated]...\n' + text[-3000:]


def bm25(documents, query):
    counts = [Counter(d) for d in documents]
    n = len(documents)
    df = Counter(w for d in documents for w in set(d))
    idf = {w: math.log(1 + (n - freq + .5) / (freq + .5)) for w, freq in df.items()}
    average = sum(map(len, documents)) / max(1, n)
    scores = []
    for document, count in zip(documents, counts):
        score = 0.
        for word in query:
            freq = count[word]
            if freq:
                score += idf[word] * freq * 2.5 / (freq + 1.5 * (.25 + .75 * len(document) / max(average, 1e-9)))
        scores.append(score)
    return scores, idf


def cosine(left, right, idf=None):
    a, b = Counter(left), Counter(right)
    weight = lambda w: idf.get(w, 1.) if idf else 1.
    numerator = sum(v * b[w] * weight(w)**2 for w, v in a.items())
    denominator = math.sqrt(sum((v * weight(w))**2 for w,v in a.items()) * sum((v * weight(w))**2 for w,v in b.items()))
    return numerator / max(1e-12, denominator)


def feature_matrix(task, query, candidates):
    task_terms, query_terms = lex(task), lex(query)
    combined = task_terms + query_terms
    bodies = [clip(c['body']) for c in candidates]
    documents = [lex(body) for body in bodies]
    paths = [lex(c['path'].replace('/', ' ').replace('_', ' ')) for c in candidates]
    headers = [lex('\n'.join(body.splitlines()[:3])) for body in bodies]
    anchors = lex(' '.join(value for group in re.findall(
        r'`([^`]+)`|"([^"\n]+)"|\b([A-Za-z_]\w*(?:Error|Exception))\b', task)
        for value in group if value))
    body_scores, idf = bm25(documents, combined)
    path_scores, _ = bm25(paths, combined)
    header_scores, _ = bm25(headers, combined)
    anchor_scores, _ = bm25(documents, anchors + query_terms)
    peak = max(body_scores, default=0.)
    task_set, query_set, anchor_set = set(task_terms), set(query_terms), set(anchors)
    rare = {w for w in task_set if idf.get(w, 0) > 1.}
    coverage = lambda a,b: len(a & b) / max(1, len(a))
    weighted = sum(idf.get(w, 0) for w in task_set)
    output = []
    for i, candidate in enumerate(candidates):
        body, doc, path, header = bodies[i], set(documents[i]), set(paths[i]), set(headers[i])
        names = re.findall(r'\b(?:def|class)\s+([A-Za-z_]\w*)', body)
        literals = set(re.findall(r'["\']([^"\'\n]{1,60})["\']', body))
        identifiers = {w.lower() for w in re.findall(r'\b[A-Za-z_]\w*\b', body)}
        token_count = candidate.get('tokens', len(documents[i]) * 1.3)
        p = candidate['path'].lower()
        row = [body_scores[i], path_scores[i], header_scores[i], anchor_scores[i],
               body_scores[i]/max(1e-12, peak), body_scores[i]-peak,
               coverage(task_set,doc), coverage(query_set,doc), coverage(task_set,path), coverage(task_set,header),
               coverage(anchor_set,doc), coverage(rare,doc), sum(idf.get(w,0) for w in task_set & doc)/max(1e-12,weighted),
               cosine(combined,documents[i]), cosine(combined,documents[i],idf), cosine(combined,paths[i]), cosine(combined,headers[i]),
               math.log1p(len(documents[i])), math.log1p(len(body)), math.log1p(len(body.splitlines())), math.log1p(len(paths[i])),
               math.log1p(token_count), float(token_count <= 1450), float(len(candidate['body'])>6000),
               min(20,len(re.findall(r'\bdef\s',body)))/20, min(20,len(re.findall(r'\bclass\s',body)))/20,
               min(20,len(re.findall(r'\breturn\b',body)))/20, min(20,len(re.findall(r'\braise\b',body)))/20,
               min(20,len(re.findall(r'\bassert\b',body)))/20, min(100,len(re.findall(r'\w+\s*\(',body)))/100,
               min(10,sum(literal in task for literal in literals))/10, math.log1p(len(task_terms)), math.log1p(len(query_terms)),
               float('test' in p), float('doc' in p or p.endswith(('.md','.rst'))), float('__init__' in p),
               float('test' in task.lower()), float(any(x in task for x in ('Traceback','Error:','Exception:'))),
               float(any(re.search(r'\b'+re.escape(name)+r'\b',task+' '+query) for name in names)),
               coverage(task_set,identifiers), float(candidate['path'] in task)]
        assert len(row) == len(FEATURES)
        output.append(row)
    return output
