from typing import List, Dict, Any
from sqlmodel import Session, text
import re


class QueryProcessor:
    """
    Intelligent query processor that adapts to your actual content.
    """

    def __init__(self, session: Session):
        self.session = session
        self._domain_cache = None

    def process_query(self, query: str) -> Dict[str, Any]:
        """
        Process query intelligently based on your content.

        Args:
            query: The user's query string

        Returns:
            Dict with expanded_query, intent, confidence, and suggestions
        """
        query_lower = query.lower().strip()
        intent = self._analyze_intent(query_lower)
        expansions = self._get_content_expansions(query_lower)
        expanded_query = self._build_expanded_query(query, expansions)
        confidence = self._calculate_confidence(query_lower)

        return {
            "original_query": query,
            "expanded_query": expanded_query,
            "intent": intent,
            "confidence": confidence,
            "expansions_used": expansions,
            "should_search": confidence > 0.2,
        }

    def _is_conversational(self, text: str) -> bool:
        """
        Dynamically analyze if text is conversational.
        Uses multiple signals to determine if this is casual conversation vs a query.
        """
        conversation_indicators = {
            "greetings": {
                "hi",
                "hello",
                "hey",
                "morning",
                "afternoon",
                "evening",
                "bye",
                "goodbye",
                "see you",
            },
            "pleasantries": {"thanks", "thank", "please", "welcome", "sorry", "excuse"},
            "pronouns": {"i", "you", "we", "they"},
            "emotions": {
                "good",
                "nice",
                "great",
                "awesome",
                "cool",
                "love",
                "hate",
                "sad",
                "happy",
            },
            "responses": {"yes", "no", "okay", "ok", "sure", "alright", "fine"},
        }

        words = text.split()

        if len(words) <= 2:
            return True

        conversation_score = 0
        total_words = len(words)

        for word in words:
            for category in conversation_indicators.values():
                if word in category:
                    conversation_score += 1

        conversation_ratio = conversation_score / total_words if total_words > 0 else 0

        return conversation_ratio > 0.5 or (len(words) <= 3 and conversation_score > 0)

    def _analyze_intent(self, query: str) -> str:
        """Analyze what the user is trying to find."""
        query_lower = query.lower().strip()
        words = query_lower.split()

        if len(words) <= 3:
            if self._is_conversational(query_lower):
                return "conversation"

        if any(
            word in query_lower for word in ["what", "define", "explain", "meaning"]
        ):
            return "definition"
        elif any(word in query_lower for word in ["how", "process", "steps", "method"]):
            return "process"
        elif any(word in query_lower for word in ["where", "location", "place"]):
            return "location"
        elif any(word in query_lower for word in ["when", "time", "date", "year"]):
            return "temporal"
        elif any(word in query_lower for word in ["who", "person", "people"]):
            return "person"
        elif any(word in query_lower for word in ["why", "reason", "cause", "purpose"]):
            return "explanation"
        elif any(
            word in query_lower for word in ["compare", "difference", "versus", "vs"]
        ):
            return "comparison"
        else:
            return "general"

    def _get_content_expansions(self, query: str) -> List[str]:
        """
        Get expansions based on actual content in your database.

        Args:
            query: The user's query string
        """
        try:
            key_terms = self._extract_key_terms(query)

            if not key_terms:
                return []

            expansions = []

            for term in key_terms[:2]:
                sql_query = """
                    SELECT DISTINCT
                        content,
                        meta->>'keywords' as keywords,
                        meta->>'topic' as topic
                    FROM document_chunks
                    WHERE
                        LOWER(content) LIKE :term_pattern
                        OR LOWER(meta->>'topic') LIKE :term_pattern
                        OR LOWER(meta->>'keywords') LIKE :term_pattern
                    LIMIT 3
                """

                result = self.session.execute(
                    text(sql_query), {"term_pattern": f"%{term}%"}
                )

                for row in result:
                    if row.keywords:
                        keywords = [kw.strip() for kw in row.keywords.split(",")]
                        expansions.extend(keywords[:2])

                    if row.topic and row.topic.lower() != term:
                        expansions.append(row.topic)

                    if row.content:
                        entities = self._extract_entities(row.content)
                        expansions.extend(entities[:2])

            unique_expansions = []
            seen = set()

            for exp in expansions:
                exp_clean = exp.lower().strip()
                if (
                    exp_clean not in seen
                    and len(exp_clean) > 2
                    and exp_clean not in query
                    and len(unique_expansions) < 5
                ):
                    seen.add(exp_clean)
                    unique_expansions.append(exp)

            return unique_expansions

        except Exception:
            return []

    def _extract_key_terms(self, query: str) -> List[str]:
        """Extract meaningful terms from query - supports both English and Odia."""

        stop_words = {
            "the",
            "is",
            "are",
            "was",
            "were",
            "a",
            "an",
            "and",
            "or",
            "but",
            "in",
            "on",
            "at",
            "to",
            "for",
            "of",
            "with",
            "by",
            "from",
            "up",
            "about",
            "into",
            "through",
            "during",
            "before",
            "after",
            "above",
            "below",
            "between",
            "among",
            "this",
            "that",
            "these",
            "those",
        }

        english_words = re.findall(r"\b[a-zA-Z]{3,}\b", query.lower())

        odia_words = re.findall(r"[\u0B00-\u0B7F]+", query)

        meaningful_english = [
            word for word in english_words if word not in stop_words and len(word) > 2
        ]

        meaningful_odia = []
        for word in odia_words:
            clean_word = re.sub(
                r"[।।\u0B66-\u0B6F\u0B01\u0B02\u0B03\u0B0C\u0B3C\u0B62\u0B63\u0B70\u0B71\u0B72-\u0B77]",
                "",
                word,
            )
            if len(clean_word) > 1:
                meaningful_odia.append(clean_word)

        all_meaningful = meaningful_english + meaningful_odia
        return sorted(all_meaningful, key=len, reverse=True)

    def _extract_entities(self, content: str) -> List[str]:
        """Simple entity extraction from content."""

        entities = []
        words = content.split()

        for word in words:
            if (
                word[0].isupper()
                and len(word) > 3
                and word.isalpha()
                and not word.isupper()
            ):
                entities.append(word)

        return entities[:5]

    def _build_expanded_query(self, original: str, expansions: List[str]) -> str:
        """Build expanded query with related terms."""

        if not expansions:
            return original

        relevant_expansions = expansions[:3]
        expansion_text = " ".join(relevant_expansions)

        return f"{original} {expansion_text}"

    def _calculate_confidence(self, query: str) -> float:
        """
        Calculate confidence that we can answer this query based on content.
        Supports both English and Odia text.

        Args:
            query: The user's query string
        """
        try:
            key_terms = self._extract_key_terms(query)

            if not key_terms:
                if len(query.strip()) > 0:
                    return 0.5
                return 0.2

            matches = 0
            total_terms = len(key_terms[:3])

            for term in key_terms[:3]:
                sql_query = """
                    SELECT COUNT(*) as count
                    FROM document_chunks
                    WHERE
                        content ILIKE :term_pattern
                        OR LOWER(content) LIKE LOWER(:term_pattern_exact)
                        OR LOWER(meta->>'topic') LIKE LOWER(:term_pattern_exact)
                        OR LOWER(meta->>'keywords') LIKE LOWER(:term_pattern_exact)
                """
                result = self.session.execute(
                    text(sql_query),
                    {"term_pattern": f"%{term}%", "term_pattern_exact": f"%{term}%"},
                ).scalar_one()

                if result > 0:
                    matches += 1

            if total_terms == 0:
                return 0.5

            confidence = matches / total_terms
            return min(confidence + 0.2, 0.9)

        except Exception:
            return 0.5
