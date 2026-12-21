/* English and Ukrainian texts. The language choice is shared with the old UI. */
const TEXT = {
  en: {
    library: 'Library', newSong: 'New song', sound: 'Sound', more: 'More', language: 'Language', close: 'Close', cancel: 'Cancel',
    shortcuts: 'Keyboard shortcuts', oldUi: 'Open the old interface',
    outputDevice: 'Play through', systemDefault: 'System default', deviceN: 'Output {n}', findDevices: 'Show device names', testSound: 'Test sound',
    findDevicesHint: 'The browser only reveals device names after you allow microphone access. Nothing is recorded.',
    hwGpu: 'Analysis runs on {name}, {vram} GB', hwCpu: 'Analysis runs on the processor (no NVIDIA GPU found)',
    emptyTitle: 'Take a song apart', emptyText: 'Add a song and StemVision splits it into vocals, guitar, bass, drums and keys, then writes out the notes, TAB, chords and lyrics. Everything stays on this computer.',
    chooseSong: 'Choose a song',
    parts: 'Parts', mixer: 'Mixer', vocals: 'Vocals', guitar: 'Guitar', bass: 'Bass', drums: 'Drums', piano: 'Piano', other: 'Other',
    m_lyrics: 'Lyrics', m_tab: 'TAB', m_staff: 'Staff', m_roll: 'Piano roll', m_grid: 'Hits', m_score: 'Full score', m_list: 'Note list',
    tuning: 'Tuning', auto: 'Auto ({name})', position: 'Hand position', posAuto: 'Easiest', posLow: 'Frets 0–5', posMid: 'Frets 5–12',
    outdated: 'This song was analyzed by an older version. Update its notes and beats',
    editLyrics: 'Edit lyrics', print: 'Print or save PDF', export: 'Download', view: 'View',
    exWav: '{part}, audio (WAV)', exMidi: '{part}, notes (MIDI)', exLrc: 'Lyrics (LRC)',
    zoom: 'Visible time:', sec: 's', perLine: 'Bars per line', autoLine: 'Automatic', scoreShows: 'Show', staffAndTab: 'Both', staff: 'Staff', tab: 'TAB',
    noteNames: 'Note names', mergeRepeats: 'Join split notes', snap: 'Snap to sixteenths', darkPaper: 'Dark paper',
    beatsPerBar: 'Beats per bar', moveBars: 'Bar lines are on the wrong beat?', beatEarlier: 'One beat earlier', beatLater: 'One beat later',
    again: 'Transcribe this song again', againHint: 'Writes the notes, drums and beats again from the saved audio. Lyrics stay as they are.', updated: '“{name}” has new notes and beats.',
    resetMix: 'Reset mixer', mute: 'Mute {part}', solo: 'Solo {part}', volumeOf: '{part} volume',
    toStart: 'Back to start', prevBar: 'Previous bar', nextBar: 'Next bar', play: 'Play', pause: 'Pause', bar: 'Bar {n}', next: 'Next',
    speed: 'Speed', slower: 'Slower', faster: 'Faster', speedReset: 'Back to full speed',
    loop: 'Loop', loopStart: 'Start the loop here', loopEnd: 'End the loop here', loopClear: 'Remove the loop', loopBars: 'Loop: bars {a}–{b}', loopBar: 'Loop: bar {a}',
    metronome: 'Metronome', click: 'Click', countIn: 'Count-in', counting: 'Count-in {n}', volume: 'Volume',
    loading: 'Loading audio, {n} of {total}', loadFailed: 'Could not load the audio: {msg}',
    search: 'Search songs', noMatch: 'No song matches “{q}”.', noSongs: 'No songs yet.', del: 'Delete', delSure: 'Delete from disk', keep: 'Keep', deleted: 'Song deleted.',
    pickFile: 'Choose a file or drop it here', formats: 'MP3, WAV, FLAC, OGG, M4A, or video: MP4, MKV, MOV',
    splitInto: 'Split into', six: '6 parts: vocals, guitar, bass, drums, piano, other', four: '4 parts: vocals, bass, drums, other. Faster.',
    lyricsModel: 'Lyrics recognition', wLarge: 'Best (1.6 GB model)', wMedium: 'Better (1.5 GB model)', wSmall: 'Good (480 MB model)', wBase: 'Fastest (145 MB model)',
    sungIn: 'Sung in', detect: 'Detect automatically', useGpu: 'Use the graphics card (much faster)',
    offlineHint: 'Each model downloads once, the first time you use it. After that, everything works offline.',
    analyze: 'Analyze song', dropAnywhere: 'Drop the song to add it',
    uploading: 'Copying the file, {n}%', cancelJob: 'Cancel', cancelling: 'Cancelling…', dismiss: 'Dismiss', failed: 'Analysis failed: {msg}',
    offline: 'No connection to StemVision. Is the server window still open?', lost: 'The server was restarted, so this analysis stopped. Add the song again.',
    ready: '“{name}” is ready.', open: 'Open',
    lyricsHint: 'One line per row: time, then the words. Lines you leave alone keep their word-by-word timing.',
    saveLyrics: 'Save lyrics', lyricsBad: 'Row {n} needs a time first, like 1:05.30 Words of the line', saved: 'Lyrics saved.',
    noLyrics: 'No lyrics found in this song. Use “Edit lyrics” to add them.', lyricsFailed: 'Lyrics recognition failed for this song. If you were offline, its model may not have been downloaded yet.',
    noNotes: 'No notes found. This instrument is probably silent in this song.',
    c_bar: 'Bar', c_time: 'Time', c_note: 'Note', c_length: 'Length', c_string: 'String', c_fret: 'Fret', c_hit: 'Drum',
    d_hihat: 'Hi-hat', d_toms: 'Toms', d_snare: 'Snare', d_kick: 'Kick', error: 'Something went wrong: {msg}',
    k_play: 'Play or pause', k_bars: 'Previous or next bar', k_start: 'Back to start', k_loop: 'Set loop start, loop end', k_loopOn: 'Loop on or off', k_part: 'Open a part',
    k_ms: 'Mute or solo the open part', k_speed: 'Slower or faster', k_click: 'Metronome click', k_countIn: 'Count-in before playing and before each loop', k_ruler: 'Drag on the bar numbers', k_rulerDo: 'Loop those bars', k_space: 'Space',
  },
  uk: {
    library: 'Бібліотека', newSong: 'Нова пісня', sound: 'Звук', more: 'Ще', language: 'Мова', close: 'Закрити', cancel: 'Скасувати',
    shortcuts: 'Клавіші керування', oldUi: 'Відкрити старий інтерфейс',
    outputDevice: 'Відтворювати через', systemDefault: 'Системний пристрій', deviceN: 'Вихід {n}', findDevices: 'Показати назви', testSound: 'Перевірити звук',
    findDevicesHint: 'Браузер показує назви пристроїв лише після дозволу на мікрофон. Нічого не записується.',
    hwGpu: 'Аналіз виконує {name}, {vram} ГБ', hwCpu: 'Аналіз виконує процесор (відеокарту NVIDIA не знайдено)',
    emptyTitle: 'Розберіть пісню на партії', emptyText: 'Додайте пісню, і StemVision розділить її на вокал, гітару, бас, ударні та клавішні, а потім запише ноти, таби, акорди й текст. Усе лишається на цьому комп’ютері.',
    chooseSong: 'Обрати пісню',
    parts: 'Партії', mixer: 'Мікшер', vocals: 'Вокал', guitar: 'Гітара', bass: 'Бас', drums: 'Ударні', piano: 'Піаніно', other: 'Інше',
    m_lyrics: 'Текст', m_tab: 'Таби', m_staff: 'Ноти', m_roll: 'Піанорол', m_grid: 'Удари', m_score: 'Уся партитура', m_list: 'Список нот',
    tuning: 'Стрій', auto: 'Авто ({name})', position: 'Позиція руки', posAuto: 'Найзручніша', posLow: 'Лади 0–5', posMid: 'Лади 5–12',
    outdated: 'Цю пісню аналізувала старіша версія. Оновити ноти й долі',
    editLyrics: 'Редагувати текст', print: 'Друк або PDF', export: 'Завантажити', view: 'Вигляд',
    exWav: '{part}, звук (WAV)', exMidi: '{part}, ноти (MIDI)', exLrc: 'Текст пісні (LRC)',
    zoom: 'Видимий час:', sec: 'с', perLine: 'Тактів у рядку', autoLine: 'Автоматично', scoreShows: 'Показувати', staffAndTab: 'Обидва', staff: 'Ноти', tab: 'Таби',
    noteNames: 'Назви нот', mergeRepeats: 'Об’єднувати розбиті ноти', snap: 'Вирівнювати по шістнадцятих', darkPaper: 'Темний папір',
    beatsPerBar: 'Долей у такті', moveBars: 'Тактові риски не на тій долі?', beatEarlier: 'На долю раніше', beatLater: 'На долю пізніше',
    again: 'Розпізнати ноти знову', againHint: 'Записує ноти, ударні й долі заново зі збереженого звуку. Текст пісні не змінюється.', updated: '«{name}»: ноти й долі оновлено.',
    resetMix: 'Скинути мікшер', mute: 'Вимкнути: {part}', solo: 'Соло: {part}', volumeOf: 'Гучність: {part}',
    toStart: 'На початок', prevBar: 'Попередній такт', nextBar: 'Наступний такт', play: 'Грати', pause: 'Пауза', bar: 'Такт {n}', next: 'Далі',
    speed: 'Швидкість', slower: 'Повільніше', faster: 'Швидше', speedReset: 'Повна швидкість',
    loop: 'Петля', loopStart: 'Почати петлю тут', loopEnd: 'Закінчити петлю тут', loopClear: 'Прибрати петлю', loopBars: 'Петля: такти {a}–{b}', loopBar: 'Петля: такт {a}',
    metronome: 'Метроном', click: 'Клік', countIn: 'Відлік', counting: 'Відлік {n}', volume: 'Гучність',
    loading: 'Завантаження звуку, {n} з {total}', loadFailed: 'Не вдалося завантажити звук: {msg}',
    search: 'Пошук пісень', noMatch: 'Немає пісень за запитом «{q}».', noSongs: 'Поки немає пісень.', del: 'Видалити', delSure: 'Видалити з диска', keep: 'Залишити', deleted: 'Пісню видалено.',
    pickFile: 'Оберіть файл або перетягніть сюди', formats: 'MP3, WAV, FLAC, OGG, M4A або відео: MP4, MKV, MOV',
    splitInto: 'Розділити на', six: '6 партій: вокал, гітара, бас, ударні, піаніно, інше', four: '4 партії: вокал, бас, ударні, інше. Швидше.',
    lyricsModel: 'Розпізнавання тексту', wLarge: 'Найкраще (модель 1,6 ГБ)', wMedium: 'Краще (модель 1,5 ГБ)', wSmall: 'Добре (модель 480 МБ)', wBase: 'Найшвидше (модель 145 МБ)',
    sungIn: 'Мова співу', detect: 'Визначити автоматично', useGpu: 'Використовувати відеокарту (набагато швидше)',
    offlineHint: 'Кожна модель завантажується один раз, коли ви вперше її використовуєте. Далі все працює без інтернету.',
    analyze: 'Аналізувати пісню', dropAnywhere: 'Відпустіть, щоб додати пісню',
    uploading: 'Копіювання файлу, {n}%', cancelJob: 'Скасувати', cancelling: 'Скасовую…', dismiss: 'Прибрати', failed: 'Аналіз не вдався: {msg}',
    offline: 'Немає зв’язку зі StemVision. Чи відкрите вікно сервера?', lost: 'Сервер перезапустили, тому аналіз зупинився. Додайте пісню ще раз.',
    ready: '«{name}» готова.', open: 'Відкрити',
    lyricsHint: 'Кожен рядок: час, потім слова. Рядки, які ви не змінюєте, зберігають час кожного слова.',
    saveLyrics: 'Зберегти текст', lyricsBad: 'Рядок {n} має починатися з часу, наприклад 1:05.30 Слова рядка', saved: 'Текст збережено.',
    noLyrics: 'У цій пісні тексту не знайдено. Додайте його кнопкою «Редагувати текст».', lyricsFailed: 'Не вдалося розпізнати текст цієї пісні. Якщо не було інтернету, модель могла ще не завантажитися.',
    noNotes: 'Нот не знайдено. Мабуть, цей інструмент у пісні мовчить.',
    c_bar: 'Такт', c_time: 'Час', c_note: 'Нота', c_length: 'Тривалість', c_string: 'Струна', c_fret: 'Лад', c_hit: 'Барабан',
    d_hihat: 'Хай-хет', d_toms: 'Томи', d_snare: 'Малий', d_kick: 'Бочка', error: 'Щось пішло не так: {msg}',
    k_play: 'Грати або пауза', k_bars: 'Попередній або наступний такт', k_start: 'На початок', k_loop: 'Початок петлі, кінець петлі', k_loopOn: 'Увімкнути або вимкнути петлю', k_part: 'Відкрити партію',
    k_ms: 'Вимкнути або соло відкритої партії', k_speed: 'Повільніше або швидше', k_click: 'Клік метронома', k_countIn: 'Відлік перед відтворенням і кожною петлею', k_ruler: 'Протягніть по номерах тактів', k_rulerDo: 'Петля на цих тактах', k_space: 'Пробіл',
  },
};

export let lang = localStorage.getItem('stemvision_lang') === 'uk' ? 'uk' : 'en';

export function t(key, vars) {
  let s = TEXT[lang][key] ?? TEXT.en[key] ?? key;
  for (const k in vars) s = s.replace(`{${k}}`, () => vars[k]);
  return s;
}

export function setLang(value) {
  lang = value;
  localStorage.setItem('stemvision_lang', value);
}

/** Fills in every element of the page that names a text. */
export function translatePage() {
  document.documentElement.lang = lang;
  for (const el of document.querySelectorAll('[data-t]')) el.textContent = t(el.dataset.t);
  for (const el of document.querySelectorAll('[data-t-label]')) { el.setAttribute('aria-label', t(el.dataset.tLabel)); if (el.tagName === 'BUTTON') el.title = t(el.dataset.tLabel); }
  for (const el of document.querySelectorAll('[data-t-placeholder]')) { el.placeholder = t(el.dataset.tPlaceholder); el.setAttribute('aria-label', el.placeholder); }
}

const LANGUAGES = ['en', 'uk', 'pl', 'de', 'fr', 'es', 'it', 'pt', 'cs', 'sk', 'ro', 'hu', 'nl', 'sv', 'no', 'fi', 'da', 'el', 'tr', 'ru', 'ja', 'ko', 'zh', 'hi', 'ar', 'he'];
export function songLanguages() {
  const names = new Intl.DisplayNames([lang], { type: 'language' });
  return LANGUAGES.map((id) => [id, names.of(id)]);
}
