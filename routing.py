import re

PORTAL_ROUTE_TERMS = re.compile(
    r"\b(?:portal|website|web\s+page|university|admission|scholarship|"
    r"tuition|campus|student\s+support|manavrachna|mriirs)\b",
    re.IGNORECASE,
)
DOCUMENT_ROUTE_TERMS = re.compile(
    r"\b(?:document|file|handbook|uploaded|upload|pdf|docx|excel)\b",
    re.IGNORECASE,
)
GRAPH_ROUTE_TERMS = re.compile(
    r"\b(?:graph|relationship|related|connected|connection|relation)\b",
    re.IGNORECASE,
)


def choose_route(query, *, graph_entity_match=False):
    requested = {
        "document": bool(DOCUMENT_ROUTE_TERMS.search(query)),
        "graph": bool(
            GRAPH_ROUTE_TERMS.search(query) or graph_entity_match
        ),
        "portal": bool(PORTAL_ROUTE_TERMS.search(query)),
    }
    if re.search(r"\b(?:compare|both|combined|all sources)\b", query, re.I):
        if requested["portal"] or requested["graph"]:
            requested["document"] = True
    active_sources = [source for source, selected in requested.items() if selected]
    if len(active_sources) > 1:
        return "combined", requested
    if active_sources:
        return active_sources[0], requested
    requested["document"] = True
    return "document", requested
