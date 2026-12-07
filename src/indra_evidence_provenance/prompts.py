"""Historical v7 prompts; abstracts are limited to 1,500 characters."""
from importlib.resources import files

SYSTEM_PROMPT = files(__package__).joinpath('resources/provenance_v7.txt').read_text()


def build_user_prompt(statement_english, evidences):
    items = [{'statement_english': statement_english, 'evidence': ev} for ev in evidences]
    return _build_prompt(items, statement_english)


def build_batch_user_prompt(batch_items):
    return _build_prompt(batch_items)


def _build_prompt(items, statement_english=None):
    batched = statement_english is None
    if batched:
        parts = [
            'Classify each of the following evidence sentences.',
            'Each evidence belongs to an INDRA statement; use the INDRA statement text '
            'together with the sentence and paper context.\n',
            f'Evidence sentences in this batch: {len(items)}.\n',
        ]
    else:
        parts = [f'INDRA Statement: {statement_english}\n',
                 f'Classify each of the following {len(items)} evidence sentences.\n']

    abstracts, titles = {}, {}
    for item in items:
        ev = item['evidence']
        pmid = ev.get('pmid')
        if pmid and ev.get('abstract') and pmid not in abstracts:
            abstracts[pmid] = _abstract(ev['abstract'])
        if pmid and ev.get('paper_title') and pmid not in titles:
            titles[pmid] = ev['paper_title']

    grouped = len(abstracts) < len(items)
    if grouped:
        parts.append('--- Paper contexts (referenced by PMID) ---')
        for pmid, abstract in abstracts.items():
            parts.extend([f'PMID {pmid}: Title: {titles.get(pmid, "")}',
                          f'Abstract: {abstract}', ''])
    for index, item in enumerate(items):
        ev = item['evidence']
        parts.append(f'--- Evidence {index} ---')
        if batched:
            parts.append(f'INDRA Statement: {item["statement_english"]}')
        parts.append(f'Sentence: {ev["evidence_text"]}')
        if grouped:
            pmid = ev.get('pmid')
            if pmid and pmid in abstracts:
                parts.append(f'Paper: PMID {pmid} (see abstract above)')
            elif pmid:
                parts.append(f'PMID: {pmid} (abstract not available)')
            else:
                parts.append('Paper: not available')
        else:
            if ev.get('paper_title'):
                parts.append(f'Paper title: {ev["paper_title"]}')
            parts.append(f'Abstract: {_abstract(ev["abstract"])}'
                         if ev.get('abstract') else 'Abstract: Not available')
        parts.append('')
    parts.append("Return a JSON object with key 'classifications' containing exactly "
                 f'{len(items)} classification objects.')
    return '\n'.join(parts)


def _abstract(text):
    return text[:1500] + '...' if len(text) > 1500 else text
