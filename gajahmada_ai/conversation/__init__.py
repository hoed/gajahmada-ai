"""Conversational Intelligence layer (Release 2.6, additive): intents, memory, quality gate, composer."""
from gajahmada_ai.conversation.composer import ComposedResponse, ResponseComposer, naturalize, split_sources
from gajahmada_ai.conversation.intents import (
    STRATEGIES,
    ConversationIntent,
    ConversationIntentClassifier,
    IntentResult,
    detect_language,
)
from gajahmada_ai.conversation.memory import ConversationMemoryStore, ConversationSession, ResolvedQuery
from gajahmada_ai.conversation.quality import QualityReport, assess_generation_quality

__all__ = [
    "ComposedResponse", "ResponseComposer", "naturalize", "split_sources", "STRATEGIES", "ConversationIntent",
    "ConversationIntentClassifier", "IntentResult", "detect_language", "ConversationMemoryStore",
    "ConversationSession", "ResolvedQuery", "QualityReport", "assess_generation_quality",
]
