import {
  useState,
  useEffect
} from "react";

import API from "../../services/api";

import "./ChatSection.css";

function ChatSection({
  clearChat
}) {
  const [question, setQuestion] =
    useState("");

  const [messages, setMessages] =
    useState([]);
  const [isSending, setIsSending] = useState(false);

  useEffect(() => {

    if (clearChat) {

      setMessages([]);

      setQuestion("");
    }

  }, [clearChat]);

  const askQuestion = async () => {
    const submittedQuestion = question.trim();
    if (!submittedQuestion || isSending) return;

    const userMessage = {
      type: "user",
      text: submittedQuestion
    };

    setMessages((prev) => [...prev, userMessage]);
    setIsSending(true);

    try {
      const response = await API.post("/ask", { question: submittedQuestion });
      setMessages((prev) => [
        ...prev,
        {
          type: "bot",
          answer: response.data.answer,
          sources: response.data.source_documents || [],
        },
      ]);
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          type: "bot",
          answer: getErrorMessage(error),
        },
      ]);
    } finally {
      setQuestion("");
      setIsSending(false);
    }
  };

  return (

    <div className="chat-container">

      <div className="chat-messages">

        {

          messages.map(

            (msg, index) => (

              <div
                key={index}
                className={
                  msg.type === "user"
                    ? "user-msg"
                    : "bot-msg"
                }
              >

                {

                  msg.type === "user"

                    ? (

                      <p>
                        {msg.text}
                      </p>

                    )

                    : (

                      <>
                        <p>
                          {msg.answer}
                        </p>
                        {msg.sources?.length > 0 && (
                          <div className="bot-sources">
                            <strong>Sources</strong>
                            <ul>
                              {msg.sources.map((source, sourceIndex) => (
                                <li key={`${source.document_id}-${source.page_number}-${sourceIndex}`}>
                                  <span>
                                    {source.filename}
                                    {source.page_number != null && ` · page ${source.page_number}`}
                                  </span>
                                  {source.excerpt && <small>{source.excerpt}</small>}
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}
                      </>
                    )
                }

              </div>
            )
          )
        }

      </div>

      <div className="chat-input">

        <input
          type="text"
          placeholder="Ask something..."
          value={question}
          disabled={isSending}
          aria-label="Ask a question about uploaded PDFs"
          onChange={(e) =>
            setQuestion(
              e.target.value
            )
          }

          onKeyDown={(e) => {

            if (
              e.key === "Enter"
            ) {

              askQuestion();
            }
          }}

        />

        <button
          onClick={askQuestion}
          disabled={isSending || !question.trim()}
        >
          {isSending ? "Thinking..." : "Send"}
        </button>

      </div>

    </div>

  );
}

function getErrorMessage(error) {
  const detail = error.response?.data?.detail;
  if (typeof detail === "string") return detail;
  if (detail?.message) {
    return detail.error
      ? `${detail.message} ${detail.error}`
      : detail.message;
  }
  return "Something went wrong while answering your question.";
}

export default ChatSection;