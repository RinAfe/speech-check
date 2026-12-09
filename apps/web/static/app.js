const mic = document.querySelector("#mic");
const statusLine = document.querySelector("#status");
const result = document.querySelector("#result");
const rate = 16000;
let recorder;
let lastRecording;
let output;
let playing;

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function stopPlayback() {
  if (playing) playing.stop();
  playing = null;
}

async function play(event) {
  try {
    output ??= new AudioContext();
    await output.resume();
    stopPlayback();
    const buffer = lastRecording;
    const start = buffer.duration <= 2 ? 0 : Math.max(0, event.start - 0.45);
    const end = buffer.duration <= 2 ? buffer.duration : Math.min(buffer.duration, event.end + 0.65);
    const source = output.createBufferSource();
    source.buffer = buffer;
    source.connect(output.destination);
    source.onended = () => { if (playing === source) playing = null; };
    source.start(0, start, end - start);
    playing = source;
  } catch {
    statusLine.textContent = "Не удалось воспроизвести фрагмент.";
  }
}

function show(segments) {
  const events = segments.flatMap(part => part.events);
  const speakers = new Set(segments.map(part => part.speaker).filter(id => id != null));
  let headline = "Речь не распознана";
  if (segments.some(part => part.text)) {
    if (events.some(event => event.status === "flag")) headline = "Обнаружен мат";
    else headline = events.length ? "Есть сомнительные фрагменты" : "Мат не обнаружен";
  }
  result.replaceChildren(element("h2", headline));
  if (!segments.length) return;
  result.append(element("h3", "Расшифровка"));
  for (const part of segments) {
    if (speakers.size > 1) result.append(element("small", part.speaker ? "Голос " + part.speaker : "Говорящий не определён"));
    result.append(element("p", part.text));
  }
  for (const event of events) {
    const row = element("div", "");
    row.className = "event";
    const details = element("div", "");
    details.append(element("strong", event.text_hit ? "«" + event.word + "»" : "Слово не определено"));
    if (event.alternative) details.append(element("small", "Вторая версия — «" + event.alternative + "»"));
    if (speakers.size > 1 && event.speaker) details.append(element("small", "Голос " + event.speaker));
    details.append(element("small", event.status === "flag" ? "Обнаружен мат" : "Стоит прослушать"));
    const button = element("button", "▶  " + event.start.toFixed(2) + "–" + event.end.toFixed(2) + " с");
    button.className = "play";
    button.title = "Прослушать слово с запасом до и после";
    button.onclick = () => play(event);
    row.append(details, button);
    result.append(row);
  }
}

// Детектор ожидает монофонический WAV PCM16. Сохраняем те же границы времени для прослушивания.
function wavBlob(buffer) {
  const data = buffer.getChannelData(0);
  const bytes = new ArrayBuffer(44 + data.length * 2);
  const view = new DataView(bytes);
  const tag = (offset, value) => {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
  };
  tag(0, "RIFF"); view.setUint32(4, bytes.byteLength - 8, true);
  tag(8, "WAVE"); tag(12, "fmt "); view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  tag(36, "data"); view.setUint32(40, data.length * 2, true);
  for (let i = 0; i < data.length; i++) {
    const sample = Math.max(-1, Math.min(1, data[i]));
    view.setInt16(44 + i * 2, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
  }
  return new Blob([bytes], {type: "audio/wav"});
}

async function analyze(blob) {
  const decoder = new OfflineAudioContext(1, 1, rate);
  const decoded = await decoder.decodeAudioData(await blob.arrayBuffer());
  const mixer = new OfflineAudioContext(1, decoded.length, rate);
  const source = mixer.createBufferSource();
  source.buffer = decoded;
  source.connect(mixer.destination);
  source.start();
  lastRecording = await mixer.startRendering();
  const response = await fetch("/api/analyze", {method: "POST", body: wavBlob(lastRecording)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Ошибка сервера.");
  show(data.segments);
}

mic.onclick = async () => {
  if (recorder?.state === "recording") {
    mic.disabled = true;
    recorder.stop();
    return;
  }
  mic.disabled = true;
  let stream;
  try {
    stopPlayback();
    stream = await navigator.mediaDevices.getUserMedia({audio: {channelCount: 1}});
    const capture = new MediaRecorder(stream);
    const chunks = [];
    let failed = false;
    capture.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
    capture.onerror = () => { failed = true; };
    capture.onstop = async () => {
      stream.getTracks().forEach(track => track.stop());
      mic.disabled = true;
      recorder = null;
      mic.classList.remove("recording");
      mic.setAttribute("aria-label", "Записать фразу");
      statusLine.textContent = "Проверяем фразу…";
      try {
        if (failed || !chunks.length) throw new Error("Запись прервалась. Попробуйте ещё раз.");
        await analyze(new Blob(chunks, {type: capture.mimeType}));
        statusLine.textContent = "Нажмите микрофон для новой записи";
      } catch (error) {
        statusLine.textContent = error.message;
      } finally {
        mic.disabled = false;
      }
    };
    capture.start();
    recorder = capture;
    result.replaceChildren();
    lastRecording = null;
    mic.classList.add("recording");
    mic.setAttribute("aria-label", "Остановить и проверить");
    statusLine.textContent = "Идёт запись. Нажмите ещё раз, чтобы закончить.";
  } catch (error) {
    stream?.getTracks().forEach(track => track.stop());
    statusLine.textContent = error.name === "NotAllowedError" ? "Разрешите браузеру доступ к микрофону." : "Не удалось начать запись. Проверьте микрофон и доступ браузера.";
  } finally {
    mic.disabled = false;
  }
};
