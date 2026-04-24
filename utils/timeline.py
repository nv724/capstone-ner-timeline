"""
Timeline extraction and generation.

Extracts DATE entities from NER predictions, parses years,
associates with source sentences, and orders chronologically.
"""
import re
import spacy
from typing import List, Tuple, Optional
from dateutil.parser import parse as dateparse


def extract_entities_from_bio(
    tokens: List[str], bio_tags: List[str], target_type: str = "DATE"
) -> List[Tuple[str, int, int]]:
    """
    Extract entity spans from BIO-tagged token sequences.
    Returns list of (entity_text, start_idx, end_idx).
    """
    entities = []
    current_entity = []
    current_type = None
    start_idx = 0

    for i, (token, tag) in enumerate(zip(tokens, bio_tags)):
        if tag.startswith("B-"):
            # Save previous entity if any
            if current_entity and current_type == target_type:
                entities.append((" ".join(current_entity), start_idx, i))
            current_entity = [token]
            current_type = tag[2:]
            start_idx = i
        elif tag.startswith("I-") and tag[2:] == current_type:
            current_entity.append(token)
        else:
            if current_entity and current_type == target_type:
                entities.append((" ".join(current_entity), start_idx, i))
            current_entity = []
            current_type = None

    # Don't forget last entity
    if current_entity and current_type == target_type:
        entities.append((" ".join(current_entity), start_idx, len(tokens)))

    return entities


def parse_year_from_entity(entity_text: str) -> Optional[int]:
    """
    Try to extract a 4-digit year from an entity string.
    Handles: "1848", "March 1848", "July 4, 1776", "the 1920s", etc.
    """
    # Direct 4-digit year pattern
    match = re.search(r'\b(\d{4})\b', entity_text)
    if match:
        year = int(match.group(1))
        if 1000 <= year <= 2100:
            return year

    # Try dateutil
    try:
        parsed = dateparse(entity_text, fuzzy=True)
        if 1000 <= parsed.year <= 2100:
            return parsed.year
    except (ValueError, OverflowError):
        pass

    return None


def build_timeline_from_predictions(
    all_tokens: List[List[str]],
    all_tags: List[List[str]],
    all_sentences: List[str],
) -> List[Tuple[int, str]]:
    """
    Build a chronological timeline from NER predictions.
    Returns sorted list of (year, sentence) tuples.
    """
    timeline = []
    seen = set()

    for tokens, tags, sentence in zip(all_tokens, all_tags, all_sentences):
        date_entities = extract_entities_from_bio(tokens, tags, "DATE")
        for entity_text, _, _ in date_entities:
            year = parse_year_from_entity(entity_text)
            if year is not None:
                # Deduplicate by (year, sentence hash)
                key = (year, hash(sentence.strip()[:100]))
                if key not in seen:
                    seen.add(key)
                    timeline.append((year, sentence.strip()))

    timeline.sort(key=lambda x: x[0])
    return timeline


def build_spacy_timeline(text: str, model: str = "en_core_web_sm") -> List[Tuple[int, str]]:
    """
    Build a timeline using SpaCy's pretrained NER as a baseline.
    """
    nlp = spacy.load(model)
    nlp.max_length = 5_000_000
    doc = nlp(text)

    timeline = []
    seen = set()

    for ent in doc.ents:
        if ent.label_ == "DATE":
            year = parse_year_from_entity(ent.text)
            if year is not None:
                sentence = ent.sent.text.strip()
                key = (year, hash(sentence[:100]))
                if key not in seen:
                    seen.add(key)
                    timeline.append((year, sentence))

    timeline.sort(key=lambda x: x[0])
    return timeline


def save_timeline(timeline: List[Tuple[int, str]], output_path: str):
    """Write timeline to a text file."""
    with open(output_path, "w", encoding="utf-8") as f:
        for year, sentence in timeline:
            # Clean up the sentence for readability
            clean = " ".join(sentence.split())
            f.write(f"{year}: {clean}\n")
    print(f"[Timeline] Saved {len(timeline)} entries to {output_path}")
