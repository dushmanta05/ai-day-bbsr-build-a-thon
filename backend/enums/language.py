from enum import Enum


class OutputLanguage(str, Enum):
    """Enum for supported output languages in chat responses"""

    ODIA = "odia"
    ENGLISH = "english"

    @classmethod
    def get_default(cls) -> "OutputLanguage":
        """Get the default output language"""
        return cls.ODIA

    @classmethod
    def get_language_name(cls, language: "OutputLanguage") -> str:
        """Get human-readable language name"""
        language_names = {cls.ODIA: "ଓଡ଼ିଆ (Odia)", cls.ENGLISH: "English"}
        return language_names.get(language, language.value)

    @classmethod
    def get_language_prompt_instruction(cls, language: "OutputLanguage") -> str:
        """Get prompt instruction for the specified language"""
        instructions = {
            cls.ODIA: "Please respond in Odia language (ଓଡ଼ିଆ ଭାଷାରେ ଉତ୍ତର ଦିଅନ୍ତୁ).",
            cls.ENGLISH: "Please respond in English language.",
        }
        return instructions.get(language, instructions[cls.ENGLISH])
