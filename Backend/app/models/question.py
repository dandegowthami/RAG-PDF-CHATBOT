from pydantic import BaseModel, Field, field_validator


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)

    @field_validator("question")
    @classmethod
    def validate_question(cls, question: str) -> str:
        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("Question must not be empty.")
        return normalized_question