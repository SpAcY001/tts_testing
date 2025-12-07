import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useMicrophoneStream } from "./hooks/useMicrophoneStream";

type Message = {
  id: string;
  role: "user" | "assistant";
  text: string;
  emotion?: string;
  audioUrl?: string;
};

const WS_URL =
  import.meta.env.VITE_ASSISTANT_WS ??
  `ws://${window.location.hostname}:8100/ws/assistant`;

function base64ToAudioUrl(base64: string | undefined) {
  if (!base64) return undefined;
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  const blob = new Blob([bytes], { type: "audio/wav" });
  return URL.createObjectURL(blob);
}

export default function App() {
  const wsRef = useRef<WebSocket | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [connected, setConnected] = useState(false);
  const [logLines, setLogLines] = useState<string[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [pendingTranscript, setPendingTranscript] = useState("");
  const [isProcessing, setIsProcessing] = useState(false);

  const appendLog = useCallback((line: string) => {
    setLogLines((prev) => {
      const next = [...prev, `${new Date().toLocaleTimeString()} ${line}`];
      return next.slice(-10);
    });
  }, []);

  const chunkCountRef = useRef(0);
  
  const sendChunk = useCallback(
    (base64Chunk: string, isLast: boolean) => {
      if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
        console.log("WebSocket not ready, dropping chunk");
        return;
      }
      chunkCountRef.current += 1;
      if (isLast) {
        console.log(`Sending final chunk (total chunks: ${chunkCountRef.current})`);
        chunkCountRef.current = 0;
      }
      wsRef.current.send(
        JSON.stringify({
          event: "chunk",
          session_id: sessionId,
          audio_base64: base64Chunk,
          is_last: isLast,
        }),
      );
    },
    [sessionId],
  );

  const { start, stop, isRecording } = useMicrophoneStream(sendChunk);

  useEffect(() => {
    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;
    ws.onopen = () => {
      setConnected(true);
      appendLog("Connected to orchestrator");
      ws.send(JSON.stringify({ event: "start" }));
    };
    ws.onclose = () => {
      setConnected(false);
      appendLog("Socket closed");
    };
    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.event === "session") {
        setSessionId(data.session_id);
        appendLog(`Session ready: ${data.session_id}`);
        return;
      }
      if (data.event === "error") {
        appendLog(`Error: ${data.detail || "Unknown error"}`);
        setIsProcessing(false);
        setPendingTranscript("");
        setMessages((prev) => [
          ...prev,
          {
            id: `error-${Date.now()}`,
            role: "assistant",
            text: `Error: ${data.detail || "Unknown error"}`,
          },
        ]);
        return;
      }
      if (data.event === "reply") {
        appendLog("Assistant replied");
        setIsProcessing(false);
        const audioUrl = base64ToAudioUrl(data.audio_base64);
        setPendingTranscript("");
        setMessages((prev) => [
          ...prev,
          {
            id: `${data.session_id}-user-${prev.length}`,
            role: "user",
            text: data.transcript,
          },
          {
            id: `${data.session_id}-assistant-${prev.length}`,
            role: "assistant",
            text: data.llm_response,
            emotion: data.emotion,
            audioUrl,
          },
        ]);
        return;
      }
      if (data.event === "transcript") {
        setPendingTranscript(data.text);
        if (!data.text) {
          // Empty transcript means no speech detected
          setIsProcessing(false);
          appendLog("No speech detected");
        }
      }
    };
    return () => {
      ws.close();
    };
  }, [appendLog]);

  const handleRecordToggle = async () => {
    if (isRecording) {
      appendLog("Stopping recording...");
      stop();
      setIsProcessing(true);
      appendLog("Stopped - processing audio...");
    } else {
      appendLog("Starting microphone...");
      await start();
      appendLog("Recording... (click Stop when done)");
    }
  };

  const statusText = useMemo(() => {
    if (!connected) return "Connecting...";
    if (isProcessing) return "Processing...";
    if (isRecording) return "Listening";
    return "Idle";
  }, [connected, isRecording, isProcessing]);

  return (
    <div className="card">
      <div className="status-bar">
        <div>Status: {statusText}</div>
        <div>Session: {sessionId ?? "—"}</div>
      </div>
      <div className="controls">
        <button
          className={isRecording ? "stop" : "record"}
          onClick={handleRecordToggle}
          disabled={!connected}
        >
          {isRecording ? "Stop" : "Hold to Talk"}
        </button>
        <button onClick={() => setMessages([])}>Clear</button>
      </div>
      <div className="stream-log">
        {pendingTranscript ? (
          <div>Partial transcript: {pendingTranscript}</div>
        ) : (
          logLines.map((line) => <div key={line}>{line}</div>)
        )}
      </div>
      <div className="messages">
        {messages.map((message) => (
          <div key={message.id} className="message">
            <h4>
              {message.role.toUpperCase()} {message.emotion ?? ""}
            </h4>
            <div>{message.text}</div>
            {message.audioUrl && (
              <audio
                className="audio-player"
                src={message.audioUrl}
                controls
                preload="auto"
              />
            )}
          </div>
        ))}
      </div>
    </div>
  );
}


