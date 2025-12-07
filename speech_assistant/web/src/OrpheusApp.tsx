import { FormEvent, useMemo, useState } from "react";

const ORPHEUS_API_BASE =
  import.meta.env.VITE_ORPHEUS_API ?? `http://${window.location.hostname}:8011`;

const EMOTION_TAGS = [
  "",
  "<neutral>",
  "<laugh>",
  "<giggle>",
  "<sigh>",
  "<whisper>",
  "<excited>",
  "<curious>",
  "<angry>",
];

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

export default function OrpheusApp() {
  const [text, setText] = useState(
    "Hey there! This is the Orpheus streaming voice. How do I sound today?",
  );
  const [emotion, setEmotion] = useState("<neutral>");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | undefined>(undefined);
  const [snacTokens, setSnacTokens] = useState<number | null>(null);

  const emotionOptions = useMemo(
    () =>
      EMOTION_TAGS.map((tag) => (
        <option key={tag || "none"} value={tag}>
          {tag ? tag : "No tag"}
        </option>
      )),
    [],
  );

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setIsLoading(true);
    setError(null);
    setAudioUrl(undefined);
    setSnacTokens(null);

    try {
      const payload = {
        text: emotion && !text.trim().startsWith("<") ? `${emotion} ${text}` : text,
        emotion,
        temperature: 0.7,
        top_p: 0.9,
        max_new_tokens: 896,
      };
      const resp = await fetch(`${ORPHEUS_API_BASE}/synthesize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} ${resp.statusText}`);
      }
      const data = await resp.json();
      setSnacTokens(data.snac_tokens ?? null);
      setAudioUrl(base64ToAudioUrl(data.audio_base64 ?? data.audio_wav_base64));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unknown error");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="orpheus-card">
      <h2>Orpheus Streaming (Text → Speech)</h2>
      <p>
        Enter any prompt (optionally with an emotion tag) and the Orpheus streaming
        service will synthesize high-fidelity audio via the SNAC decoder.
      </p>
      <form className="orpheus-form" onSubmit={handleSubmit}>
        <label className="form-group">
          <span>Emotion Tag</span>
          <select
            value={emotion}
            onChange={(e) => setEmotion(e.target.value)}
            disabled={isLoading}
          >
            {emotionOptions}
          </select>
        </label>
        <label className="form-group">
          <span>Prompt</span>
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={4}
            disabled={isLoading}
          />
        </label>
        <button type="submit" disabled={isLoading || !text.trim()}>
          {isLoading ? "Synthesizing..." : "Generate Speech"}
        </button>
      </form>
      {error && <div className="error-box">Error: {error}</div>}
      {snacTokens != null && (
        <div className="snac-stats">
          SNAC tokens generated: <strong>{snacTokens}</strong>
        </div>
      )}
      {audioUrl && (
        <audio className="audio-player" src={audioUrl} controls autoPlay preload="auto" />
      )}
    </div>
  );
}









