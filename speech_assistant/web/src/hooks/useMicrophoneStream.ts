import { useCallback, useEffect, useRef, useState } from "react";

type ChunkHandler = (base64Chunk: string, isLast: boolean) => void;

const CHUNK_SIZE = 4096;

function pcm16ToBase64(buffer: ArrayBuffer) {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  const block = 0x8000;
  for (let i = 0; i < bytes.length; i += block) {
    binary += String.fromCharCode(...bytes.subarray(i, i + block));
  }
  return btoa(binary);
}

function floatTo16BitPCM(input: Float32Array) {
  const output = new Int16Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    const s = Math.max(-1, Math.min(1, input[i]));
    output[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return output.buffer;
}

export function useMicrophoneStream(onChunk: ChunkHandler) {
  const [isRecording, setIsRecording] = useState(false);
  const audioContextRef = useRef<AudioContext | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const stop = useCallback(() => {
    console.log("useMicrophoneStream: stop() called");
    setIsRecording(false);
    processorRef.current?.disconnect();
    streamRef.current?.getTracks().forEach((track) => track.stop());
    audioContextRef.current?.close();
    processorRef.current = null;
    audioContextRef.current = null;
    streamRef.current = null;
    console.log("useMicrophoneStream: sending final chunk with is_last=true");
    onChunk("", true);
  }, [onChunk]);

  const start = useCallback(async () => {
    if (isRecording) return;
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const audioContext = new AudioContext({ sampleRate: 16000 });
    const source = audioContext.createMediaStreamSource(stream);
    const processor = audioContext.createScriptProcessor(CHUNK_SIZE, 1, 1);

    processor.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0);
      const pcmBuffer = floatTo16BitPCM(input);
      const base64Chunk = pcm16ToBase64(pcmBuffer);
      if (base64Chunk.length > 0) {
        onChunk(base64Chunk, false);
      }
    };

    source.connect(processor);
    processor.connect(audioContext.destination);

    streamRef.current = stream;
    audioContextRef.current = audioContext;
    processorRef.current = processor;
    setIsRecording(true);
  }, [isRecording, onChunk]);

  useEffect(() => {
    return () => {
      stop();
    };
  }, [stop]);

  return {
    start,
    stop,
    isRecording,
  };
}


