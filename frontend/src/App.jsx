
import { useState, useRef, useEffect } from "react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

function App() {

  const [messages, setMessages] = useState([]);

  const [input, setInput] = useState("");

  const [loading, setLoading] = useState(false);

  const [error, setError] = useState("");

  const bottomRef = useRef(null);


  // Automatically scroll to latest message
  useEffect(() => {

    bottomRef.current?.scrollIntoView({
      behavior: "smooth"
    });

  }, [messages, loading]);


  // Send query to FastAPI
  const sendMessage = async () => {

    const question = input.trim();

    if (!question || loading) return;

    setError("");
    setInput("");

    const userMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: question
    };

    setMessages(previous => [
      ...previous,
      userMessage
    ]);

    setLoading(true);

    try {

      const response = await fetch(
        `${API_URL}/query`,
        {
          method: "POST",

          headers: {
            "Content-Type": "application/json"
          },

          body: JSON.stringify({
            query: question
          })
        }
      );

      if (!response.ok) {

        const errorData = await response.json();

        throw new Error(
          errorData.detail || "Request failed"
        );
      }

      const data = await response.json();

      const assistantMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: data.answer,
        latency: data.latency_ms,
        sources: data.sources || []
      };

      setMessages(previous => [
        ...previous,
        assistantMessage
      ]);

    } catch (err) {

      setError(err.message);

    } finally {

      setLoading(false);

    }
  };


  // Handle Enter key
  const handleKeyDown = (event) => {

    if (
      event.key === "Enter" &&
      !event.shiftKey
    ) {

      event.preventDefault();
      sendMessage();

    }
  };


  // Start a new conversation
  const clearChat = () => {

    setMessages([]);
    setError("");

  };


  return (

    <div className="app-container">

      <header className="header">

        <div className="brand">
          <div className="brand-icon">R</div>

          <div>
            <h2>Enterprise AI</h2>
            <span>Knowledge Assistant</span>
          </div>
        </div>

        <button
          className="new-chat-button"
          onClick={clearChat}
        >
          + New chat
        </button>

      </header>


      <main className="chat-container">

        {messages.length === 0 ? (

          <div className="welcome">

            <div className="welcome-icon">✦</div>

            <h1>How can I help you?</h1>

            <p>
              Ask questions about your enterprise documents.
              I'll retrieve relevant information and generate answers.
            </p>

            <div className="suggestions">

              <button onClick={() =>
                setInput("What is the claim tracking process?")
              }>
                Explain claim tracking
              </button>

              <button onClick={() =>
                setInput("Summarize the uploaded documents.")
              }>
                Summarize documents
              </button>

            </div>

          </div>

        ) : (

          <div className="messages">

            {messages.map(message => (

              <div
                key={message.id}
                className={`message ${message.role}`}
              >

                <div className="message-label">
                  {message.role === "user"
                    ? "You"
                    : "Enterprise AI"}
                </div>

                <div className="message-content">
                  {message.content}
                </div>

                {message.role === "assistant" && (

                  <div className="message-meta">

                    <span>
                      Latency: {message.latency} ms
                    </span>

                    {message.sources.length > 0 && (

                      <details>
                        <summary>
                          View sources
                        </summary>

                        <pre>
                          {JSON.stringify(
                            message.sources,
                            null,
                            2
                          )}
                        </pre>

                      </details>

                    )}

                  </div>

                )}

              </div>

            ))}

            {loading && (

              <div className="loading">
                <span className="dot"></span>
                <span className="dot"></span>
                <span className="dot"></span>
                <span>Generating response...</span>
              </div>

            )}

            <div ref={bottomRef} />

          </div>

        )}

        {error && (

          <div className="error-message">
            {error}
          </div>

        )}

      </main>


      <footer className="input-area">

        <div className="input-box">

          <textarea
            value={input}
            onChange={event =>
              setInput(event.target.value)
            }
            onKeyDown={handleKeyDown}
            placeholder="Ask anything about your documents..."
            rows="1"
            disabled={loading}
          />

          <button
            className="send-button"
            onClick={sendMessage}
            disabled={!input.trim() || loading}
          >
            ↑
          </button>

        </div>

        <p>
          AI-generated answers should be verified.
        </p>

      </footer>

    </div>

  );
}

export default App;
