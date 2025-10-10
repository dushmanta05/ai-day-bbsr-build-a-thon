import uuid
from typing import List, Optional, Dict, Any
from sqlmodel import Session, text
from services.embedding_service import create_embedding_for_text
import re


class SearchResult:
    """Simple container for search results."""

    def __init__(
        self,
        id: uuid.UUID,
        text: str,
        similarity: float,
        chunk_id: int,
        document_id: uuid.UUID,
        meta: Optional[Dict] = None,
    ):
        self.id = id
        self.text = text
        self.similarity = similarity
        self.chunk_id = chunk_id
        self.document_id = document_id
        self.meta = meta or {}


class OptimizedSearchService:
    """Optimized search service for vector similarity search."""

    def __init__(self, session: Session):
        self.session = session
        self._content_cache = None

    def analyze_content_domains(self) -> Dict[str, List[str]]:
        """
        Analyze your database to understand what domains/topics you actually have.
        This replaces hardcoded assumptions with real content analysis.
        """
        if self._content_cache:
            return self._content_cache

        try:
            sql_query = """
                SELECT
                    text,
                    meta->>'topic' as topic,
                    meta->>'category' as category,
                    meta->>'keywords' as keywords
                FROM document_chunks
                ORDER BY chunk_id DESC
                LIMIT 200
            """

            result = self.session.execute(text(sql_query))

            domains = {
                "topics": set(),
                "entities": set(),
                "concepts": set(),
                "locations": set(),
            }

            for row in result:
                if row.topic:
                    domains["topics"].add(row.topic.lower())
                if row.category:
                    domains["topics"].add(row.category.lower())
                if row.keywords:
                    keywords = [kw.strip().lower() for kw in row.keywords.split(",")]
                    domains["concepts"].update(keywords)

                if row.text:
                    words = row.text.split()
                    for i, word in enumerate(words):
                        if word[0].isupper() and len(word) > 3 and word.isalpha():
                            domains["entities"].add(word.lower())

                        if i < len(words) - 1 and word.endswith(","):
                            next_word = words[i + 1]
                            if next_word[0].isupper():
                                domains["locations"].add(word[:-1].lower())
                                domains["locations"].add(next_word.lower())

            self._content_cache = {
                key: list(values)[:50] for key, values in domains.items()
            }

            return self._content_cache

        except Exception:
            return {
                "topics": ["general", "information"],
                "entities": [],
                "concepts": [],
                "locations": [],
            }

    def find_similar_chunks(
        self,
        query: str,
        max_chunks: int = 5,
        similarity_threshold: float = 0.7,
        document_filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Find similar chunks using pgvector similarity search.

        This is the core method for your RAG workflow:
        1. Converts query to vector embedding
        2. Finds most similar stored chunks using cosine similarity
        3. Returns ranked results above threshold

        Args:
            query: User's question/query
            max_chunks: Maximum number of chunks to return
            similarity_threshold: Minimum similarity score (0.0-1.0)
            document_filters: Optional metadata filters (excluding creator_id/user_id)

        Returns:
            List of SearchResult objects ranked by similarity
        """
        query_embedding = create_embedding_for_text(query)

        vector_str = "[" + ",".join(map(str, query_embedding)) + "]"

        sql_query = f"""
            SELECT
                id,
                text,
                1 - (embedding <=> '{vector_str}'::vector) as similarity,
                chunk_id,
                document_id,
                meta
            FROM document_chunks
            WHERE 1 - (embedding <=> '{vector_str}'::vector) > {similarity_threshold}
        """

        if document_filters:
            for key, value in document_filters.items():
                if key != "creator_id" and key != "user_id":
                    if key == "document_id":
                        sql_query += f" AND document_id = '{value}'"
                    elif key.startswith("meta_"):
                        meta_key = key[5:]
                        escaped_value = str(value).replace("'", "''")
                        sql_query += f" AND meta->>'{meta_key}' = '{escaped_value}'"

        sql_query += f"""
            ORDER BY embedding <=> '{vector_str}'::vector
            LIMIT {max_chunks}
        """

        try:
            result = self.session.execute(text(sql_query))
        except Exception as e:
            try:
                self.session.rollback()
            except:
                pass
            raise e

        search_results = []
        for row in result:
            search_results.append(
                SearchResult(
                    id=row.id,
                    content=row.text,
                    similarity=row.similarity,
                    chunk_id=row.chunk_id,
                    document_id=row.document_id,
                    meta=row.meta,
                )
            )

        return search_results

    def find_similar_with_fallback(
        self,
        query: str,
        max_chunks: int = 5,
        similarity_threshold: float = 0.7,
        fallback_threshold: float = 0.5,
        document_filters: Optional[Dict[str, Any]] = None,
    ) -> tuple[List[SearchResult], Dict[str, Any]]:
        """
        Find similar chunks with automatic fallback and multi-strategy search.

        This method provides better user experience by:
        1. Trying original threshold
        2. Falling back to lower threshold
        3. Using keyword-based search as final fallback

        Returns:
            Tuple of (search_results, metadata)
        """
        try:
            results = self.find_similar_chunks(
                query, max_chunks, similarity_threshold, document_filters
            )
        except Exception:
            try:
                self.session.rollback()
                results = self.find_similar_chunks(
                    query, max_chunks, similarity_threshold, document_filters
                )
            except Exception:
                results = []

        metadata = {
            "original_threshold": similarity_threshold,
            "results_found": len(results),
            "fallback_used": False,
            "keyword_fallback_used": False,
        }

        if not results and fallback_threshold < similarity_threshold:
            try:
                results = self.find_similar_chunks(
                    query, max_chunks, fallback_threshold, document_filters
                )
                metadata.update(
                    {
                        "fallback_used": True,
                        "fallback_threshold": fallback_threshold,
                        "results_found": len(results),
                    }
                )
            except Exception:
                pass

        if not results and self._should_use_keyword_fallback(query):
            try:
                results = self.keyword_search_fallback(
                    query, max_chunks, document_filters
                )
                metadata.update(
                    {"keyword_fallback_used": True, "results_found": len(results)}
                )
            except Exception:
                metadata["error"] = "all_search_strategies_failed"

        return results, metadata

    def _get_dynamic_keywords_from_db(self) -> set:
        """
        Extract keywords dynamically from document metadata and content.
        This replaces hardcoded keywords with actual content from your database.
        """
        try:
            sql_query = """
                SELECT DISTINCT
                    meta->>'topic' as topic,
                    meta->>'category' as category,
                    meta->>'tags' as tags,
                    meta->>'keywords' as keywords
                FROM document_chunks
                WHERE meta IS NOT NULL
            """

            result = self.session.execute(text(sql_query))
            dynamic_keywords = set()

            for row in result:
                if row.topic:
                    dynamic_keywords.update(row.topic.lower().split())
                if row.category:
                    dynamic_keywords.update(row.category.lower().split())

                if row.tags:
                    tags = [tag.strip().lower() for tag in row.tags.split(",")]
                    dynamic_keywords.update(tags)

                if row.keywords:
                    keywords = [kw.strip().lower() for kw in row.keywords.split(",")]
                    dynamic_keywords.update(keywords)

            content_sql = """
                SELECT text FROM document_chunks
                ORDER BY chunk_id DESC LIMIT 100
            """

            content_result = self.session.execute(text(content_sql))
            word_freq = {}

            for row in content_result:
                words = row.text.lower().split()
                for word in words:
                    if (
                        len(word) > 3
                        and word.isalpha()
                        and word
                        not in {
                            "this",
                            "that",
                            "with",
                            "from",
                            "they",
                            "have",
                            "been",
                            "will",
                            "would",
                            "could",
                            "should",
                        }
                    ):
                        word_freq[word] = word_freq.get(word, 0) + 1

            top_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:50]
            dynamic_keywords.update([word for word, freq in top_words if freq > 2])

            return dynamic_keywords

        except Exception:
            return {
                "technology",
                "science",
                "history",
                "geography",
                "nature",
                "culture",
            }

    def _should_use_keyword_fallback(self, query: str) -> bool:
        """
        Determine if keyword fallback should be used for this query.
        Now uses dynamic keywords from your actual content.
        """
        query_lower = query.lower()
        query_words = set(query_lower.split())

        known_topics = self._get_dynamic_keywords_from_db()

        out_of_scope_indicators = {
            "mars",
            "jupiter",
            "saturn",
            "pluto",
            "alien",
            "ufo",
            "president",
            "election",
            "vote",
            "democracy",
            "politics",
            "movie",
            "film",
            "actor",
            "actress",
            "hollywood",
            "recipe",
            "cooking",
            "food",
            "restaurant",
            "menu",
        }

        if any(indicator in query_words for indicator in out_of_scope_indicators):
            return False

        if any(topic in query_lower for topic in known_topics):
            return True

        meaningful_words = [
            word
            for word in query_words
            if len(word) > 2
            and word
            not in {
                "the",
                "is",
                "are",
                "was",
                "were",
                "what",
                "who",
                "how",
                "when",
                "where",
                "why",
            }
        ]

        return len(meaningful_words) >= 2

    def keyword_search_fallback(
        self,
        query: str,
        max_chunks: int = 5,
        document_filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Intelligent keyword-based search that adapts to your content.
        Uses fuzzy matching and content analysis for better results.
        Enhanced to handle multilingual content including Odia text.
        """
        english_words = re.findall(r"\b[a-zA-Z]{3,}\b", query.lower())

        all_odia_elements = re.findall(r"[\u0B00-\u0B7F]+", query)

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
        }

        meaningful_keywords = [
            word
            for word in english_words
            if len(word) > 3 and word not in stop_words and word.isalpha()
        ]

        for word in all_odia_elements:
            clean_word = re.sub(
                r"[।।\u0B66-\u0B6F\u0B01\u0B02\u0B03\u0B0C\u0B3C\u0B62\u0B63\u0B70\u0B71\u0B72-\u0B77]",
                "",
                word,
            )
            if len(clean_word) > 1:
                meaningful_keywords.append(clean_word)

        if not meaningful_keywords and query.strip():
            meaningful_keywords.append(query.strip())

        if not meaningful_keywords:
            return []

        search_strategies = []

        exact_conditions = []
        for keyword in meaningful_keywords[:2]:
            exact_conditions.append(f"LOWER(text) LIKE LOWER('%{keyword}%')")

        if exact_conditions:
            search_strategies.append(
                {"conditions": exact_conditions, "similarity": 0.4, "strategy": "exact"}
            )

        fuzzy_conditions = []
        for keyword in meaningful_keywords[:3]:
            fuzzy_conditions.append(f"LOWER(text) LIKE LOWER('%{keyword}%')")

        if fuzzy_conditions:
            search_strategies.append(
                {
                    "conditions": fuzzy_conditions,
                    "similarity": 0.25,
                    "strategy": "fuzzy",
                }
            )

        meta_conditions = []
        for keyword in meaningful_keywords:
            meta_conditions.extend(
                [
                    f"LOWER(meta->>'topic') LIKE LOWER('%{keyword}%')",
                    f"LOWER(meta->>'keywords') LIKE LOWER('%{keyword}%')",
                    f"LOWER(meta->>'category') LIKE LOWER('%{keyword}%')",
                ]
            )

        if meta_conditions:
            search_strategies.append(
                {
                    "conditions": meta_conditions,
                    "similarity": 0.3,
                    "strategy": "metadata",
                }
            )

        all_results = []

        for strategy in search_strategies:
            try:
                sql_query = f"""
                    SELECT DISTINCT
                        id,
                        text,
                        {strategy['similarity']} as similarity,
                        chunk_id,
                        document_id,
                        meta,
                        '{strategy['strategy']}' as search_strategy
                    FROM document_chunks
                    WHERE ({' OR '.join(strategy['conditions'])})
                """

                if document_filters:
                    for key, value in document_filters.items():
                        if key != "creator_id" and key != "user_id":
                            if key == "document_id":
                                sql_query += f" AND document_id = '{value}'"
                            elif key.startswith("meta_"):
                                meta_key = key[5:]
                                escaped_value = str(value).replace("'", "''")
                                sql_query += (
                                    f" AND meta->>'{meta_key}' = '{escaped_value}'"
                                )

                sql_query += f" ORDER BY similarity DESC LIMIT {max_chunks}"

                result = self.session.execute(text(sql_query))

                for row in result:
                    content_lower = row.text.lower()
                    keyword_matches = sum(
                        1 for kw in meaningful_keywords if kw.lower() in content_lower
                    )
                    adjusted_similarity = strategy["similarity"] + (
                        keyword_matches * 0.05
                    )

                    all_results.append(
                        SearchResult(
                            id=row.id,
                            content=row.text,
                            similarity=min(adjusted_similarity, 0.5),
                            chunk_id=row.chunk_id,
                            document_id=row.document_id,
                            meta=row.meta or {},
                        )
                    )

            except Exception as e:
                continue

        seen_chunks = set()
        unique_results = []

        for result in sorted(all_results, key=lambda x: x.similarity, reverse=True):
            chunk_key = (result.chunk_id, result.document_id)
            if chunk_key not in seen_chunks:
                seen_chunks.add(chunk_key)
                unique_results.append(result)

        return unique_results[:max_chunks]

    def get_chunk_by_id(
        self, chunk_id: int, document_id: uuid.UUID
    ) -> Optional[SearchResult]:
        """Get a specific chunk by ID."""
        sql_query = """
            SELECT id, text, chunk_id, document_id, meta
            FROM document_chunks
            WHERE chunk_id = :chunk_id AND document_id = :document_id
        """

        result = self.session.execute(
            text(sql_query), {"chunk_id": chunk_id, "document_id": document_id}
        )

        row = result.first()
        if row:
            return SearchResult(
                id=row.id,
                content=row.text,
                similarity=1.0,
                chunk_id=row.chunk_id,
                document_id=row.document_id,q
                meta=row.meta,
            )
        return None

    def get_document_chunks(self, document_id: uuid.UUID) -> List[SearchResult]:
        """Get all chunks for a specific document."""
        sql_query = """
            SELECT id, text, chunk_id, document_id, meta
            FROM document_chunks
            WHERE document_id = :document_id
            ORDER BY chunk_id
        """

        result = self.session.execute(text(sql_query), {"document_id": document_id})

        chunks = []
        for row in result:
            chunks.append(
                SearchResult(
                    id=row.id,
                    content=row.text,
                    similarity=1.0,
                    chunk_id=row.chunk_id,
                    document_id=row.document_id,
                    meta=row.meta,
                )
            )

        return chunks
