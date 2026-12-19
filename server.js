const express = require('express');
const path = require('path');
const crypto = require('crypto');
const { createClient } = require('@supabase/supabase-js');

const app = express();
process.on('unhandledRejection', (err) => console.error('Unhandled Rejection:', err));
process.on('uncaughtException', (err) => console.error('Uncaught Exception:', err));

app.use(express.json({ limit: '25mb' }));

const supabaseUrl = process.env.SUPABASE_URL;
const supabaseKey = process.env.SUPABASE_KEY;
if (!supabaseUrl || !supabaseKey) {
  console.error('Missing SUPABASE_URL or SUPABASE_KEY');
}
const supabase = createClient(supabaseUrl || '', supabaseKey || '');

// 비밀번호 해싱 (scrypt)
function hashPassword(password) {
  const salt = crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, salt, 64).toString('hex');
  return `${salt}:${derived}`;
}

function verifyPassword(password, stored) {
  const [salt, key] = stored.split(':');
  const derived = crypto.scryptSync(password, salt, 64).toString('hex');
  return crypto.timingSafeEqual(Buffer.from(key, 'hex'), Buffer.from(derived, 'hex'));
}

// ===== 생성형 AI 핵심 알고리즘: Softmax + Temperature 확률 샘플링 =====
function softmaxSample(logits, temperature = 1.0) {
  const t = Math.max(0.2, Math.min(2.0, temperature));
  const maxLogit = Math.max(...logits);
  const exps = logits.map(l => Math.exp((l - maxLogit) / t));
  const sum = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map(e => e / sum);
  let r = Math.random();
  for (let i = 0; i < probs.length; i++) {
    r -= probs[i];
    if (r <= 0) return i;
  }
  return probs.length - 1;
}

// 가사 파트 파싱 ([Intro], [Chorus], [Instrumental] 등)
function parseLyricsSections(lyrics = '') {
  const lines = lyrics.split('\n').map(l => l.trim()).filter(Boolean);
  const sections = [];
  let current = { tag: 'verse', lines: [], instrumental: false };

  for (const line of lines) {
    const match = line.match(/^\[([^\]]+)\]/);
    if (match) {
      if (current.lines.length > 0 || current.instrumental) sections.push(current);
      const rawTag = match[1].toLowerCase().trim();
      const isInst = rawTag.includes('instrumental') || rawTag.includes('inst') || rawTag.includes('solo');
      current = { tag: rawTag, lines: [], instrumental: isInst };
      const rest = line.replace(/^\[[^\]]+\]/, '').trim();
      if (rest && !isInst) current.lines.push(rest);
    } else {
      current.lines.push(line);
    }
  }
  if (current.lines.length > 0 || current.instrumental) sections.push(current);
  if (sections.length === 0) {
    sections.push({ tag: 'instrumental', lines: [], instrumental: true });
  }
  return sections;
}

// 프롬프트 기반 스타일 벡터 추출
function analyzePrompt(prompt = '') {
  const p = prompt.toLowerCase();
  const isSad = /sad|ballad|감성|슬픈|피아노|이별|밤|lo-fi|lofi|chill|잔잔/.test(p);
  const isFast = /rock|edm|dance|신나는|빠른|pop|케이팝|k-pop|synth|cyber|하이퍼|드럼/.test(p);
  const isDreamy = /dream|space|우주|몽환|ambient|synthwave|시티팝|city/.test(p);
  const isJazz = /jazz|재즈|카페|cafe|bossa/.test(p);

  let bpm = 105 + Math.floor(Math.random() * 20);
  if (isSad) bpm = 74 + Math.floor(Math.random() * 18);
  if (isFast) bpm = 120 + Math.floor(Math.random() * 24);
  if (isJazz) bpm = 90 + Math.floor(Math.random() * 16);

  const scales = {
    major: [0, 2, 4, 5, 7, 9, 11],
    minor: [0, 2, 3, 5, 7, 8, 10],
    dorian: [0, 2, 3, 5, 7, 9, 10],
    pentatonic: [0, 2, 4, 7, 9]
  };
  let scaleName = isSad ? 'minor' : isJazz ? 'dorian' : isDreamy ? 'major' : (Math.random() > 0.45 ? 'major' : 'minor');
  const rootMidi = 57 + Math.floor(Math.random() * 12); // A3 ~ G#4

  return {
    bpm,
    scaleName,
    scale: scales[scaleName],
    rootMidi,
    mood: isSad ? 'ballad' : isFast ? 'upbeat' : isDreamy ? 'dreamy' : isJazz ? 'jazz' : 'pop'
  };
}

// 화성 전이 가중치 행렬 (Neural Markov Transition Matrix)
const CHORD_TRANSITIONS = [
  // 현재 도수(0~6) -> 다음 도수(0~6) 로짓 점수
  [0.2, 1.1, 0.8, 2.2, 2.5, 2.0, 0.3], // I
  [0.4, 0.2, 0.6, 1.2, 2.6, 0.7, 0.5], // ii
  [0.5, 0.8, 0.2, 2.1, 0.9, 2.4, 0.3], // iii
  [1.8, 1.4, 0.7, 0.3, 2.7, 1.2, 0.4], // IV
  [2.8, 0.6, 0.5, 1.1, 0.3, 2.2, 0.4], // V
  [0.9, 2.1, 0.8, 2.5, 1.7, 0.3, 0.3], // vi
  [2.4, 0.3, 0.5, 0.6, 1.5, 0.7, 0.1]  // vii
];

// 멜로디 음정 전이 로짓 (현재 스케일 인덱스 기준)
function generateNeuralComposition(prompt, lyrics, duration, temperature, vocalStyle) {
  const style = analyzePrompt(prompt);
  const sections = parseLyricsSections(lyrics);
  const beatDur = 60 / style.bpm;
  const totalBeats = Math.max(16, Math.round(duration / beatDur));
  const totalBars = Math.max(4, Math.ceil(totalBeats / 4));

  // 섹션별 마디 분배
  const barsPerSection = Math.max(2, Math.floor(totalBars / sections.length));
  const timeline = [];
  let curChord = softmaxSample([2.5, 0.5, 0.4, 1.4, 0.8, 2.2, 0.1], temperature);
  let curMelodyIdx = Math.floor(Math.random() * style.scale.length);

  // 드럼 패턴 확률 생성 (16스텝)
  const kickPattern = [];
  const snarePattern = [];
  const hatPattern = [];
  for (let s = 0; s < 16; s++) {
    const kLogit = (s === 0 || s === 8) ? [0.2, 3.0] : (s % 4 === 2 ? [1.2, 1.3] : [2.4, 0.4]);
    const snLogit = (s === 4 || s === 12) ? [0.2, 3.2] : [2.8, 0.2];
    const hLogit = (s % 2 === 0) ? [0.4, 2.5] : [1.4, 1.4];
    kickPattern.push(softmaxSample(kLogit, temperature));
    snarePattern.push(softmaxSample(snLogit, temperature));
    hatPattern.push(softmaxSample(hLogit, temperature));
  }

  for (let bar = 0; bar < totalBars; bar++) {
    const secIdx = Math.min(sections.length - 1, Math.floor(bar / barsPerSection));
    const sec = sections[secIdx];
    const isChorus = /chorus|drop|hook|후렴/.test(sec.tag);
    const isIntroOutro = /intro|outro|인트로|아웃트로/.test(sec.tag);
    const isInstOnly = vocalStyle === 'instrumental' || sec.instrumental || sec.lines.length === 0;

    // 4마디마다 혹은 매 마디 화성 전이
    if (bar > 0) {
      curChord = softmaxSample(CHORD_TRANSITIONS[curChord], temperature);
    }

    // 3화음 구성음
    const chordDegrees = [curChord, (curChord + 2) % style.scale.length, (curChord + 4) % style.scale.length];
    const chordMidis = chordDegrees.map((deg, idx) => {
      const octShift = (curChord + idx * 2) >= style.scale.length ? 12 : 0;
      return style.rootMidi - 12 + style.scale[deg] + octShift;
    });

    // 이 마디의 가사 음절 추출
    const secText = sec.lines.join(' ').replace(/\s+/g, '');
    const barLocalIdx = bar % barsPerSection;
    const charsPerBar = Math.max(1, Math.ceil(secText.length / barsPerSection));
    const barText = isInstOnly ? '' : secText.slice(barLocalIdx * charsPerBar, (barLocalIdx + 1) * charsPerBar);

    // 8분음표(마디당 8스텝) 멜로디 생성
    const melodySteps = [];
    for (let step = 0; step < 8; step++) {
      const playLogit = isChorus ? [0.6, 2.2] : isIntroOutro ? [1.8, 1.0] : [1.1, 1.6];
      const shouldPlay = softmaxSample(playLogit, temperature) === 1;
      if (!shouldPlay) {
        melodySteps.push(null);
        continue;
      }

      // 음정 도약 가중치 (가까운 음일수록 높은 점수, temperature가 높으면 과감한 도약)
      const noteLogits = style.scale.map((_, idx) => {
        const dist = Math.abs(idx - curMelodyIdx);
        const chordBonus = chordDegrees.includes(idx) ? 1.1 : 0;
        return 2.4 - dist * 0.65 + chordBonus;
      });
      curMelodyIdx = softmaxSample(noteLogits, temperature);
      const octave = isChorus ? 12 : 0;
      const midi = style.rootMidi + style.scale[curMelodyIdx] + octave;
      const charIndex = barText.length > 0 ? Math.floor((step / 8) * barText.length) : -1;
      melodySteps.push({
        midi,
        dur: step % 2 === 0 ? 0.5 : 0.35,
        lyricChar: charIndex >= 0 ? barText[charIndex] : ''
      });
    }

    timeline.push({
      bar,
      tag: sec.tag,
      energy: isChorus ? 1.0 : isIntroOutro ? 0.45 : 0.75,
      instrumental: isInstOnly,
      chordMidis,
      bassMidi: chordMidis[0] - 12,
      melodySteps
    });
  }

  return {
    seed: Math.floor(Math.random() * 1e9),
    bpm: style.bpm,
    mood: style.mood,
    scaleName: style.scaleName,
    duration,
    vocalStyle,
    drums: { kick: kickPattern, snare: snarePattern, hat: hatPattern },
    timeline
  };
}

// ===== AUTH API =====
app.post('/api/auth/signup', async (req, res) => {
  try {
    const { username, nickname, password } = req.body;
    if (!username || username.trim().length < 4) {
      return res.status(400).json({ error: '아이디는 4자리 이상이어야 합니다.' });
    }
    if (!nickname || nickname.trim().length < 4) {
      return res.status(400).json({ error: '닉네임은 4자리 이상이어야 합니다.' });
    }
    if (!password || !/^(?=.*[A-Za-z])(?=.*\d).{7,}$/.test(password)) {
      return res.status(400).json({ error: '비밀번호는 영문+숫자 조합 7자리 이상이어야 합니다.' });
    }

    const { data: existing } = await supabase
      .from('yiso_users')
      .select('id')
      .eq('username', username.trim())
      .maybeSingle();

    if (existing) {
      return res.status(409).json({ error: '이미 사용 중인 아이디입니다.' });
    }

    const password_hash = hashPassword(password);
    const { data, error } = await supabase
      .from('yiso_users')
      .insert([{ username: username.trim(), nickname: nickname.trim(), password_hash }])
      .select('id, username, nickname')
      .single();

    if (error) throw error;
    res.json({ user: data });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post('/api/auth/login', async (req, res) => {
  try {
    const { username, password } = req.body;
    const { data: user, error } = await supabase
      .from('yiso_users')
      .select('*')
      .eq('username', (username || '').trim())
      .maybeSingle();

    if (error || !user || !verifyPassword(password || '', user.password_hash)) {
      return res.status(401).json({ error: '아이디 또는 비밀번호가 일치하지 않습니다.' });
    }
    res.json({ user: { id: user.id, username: user.username, nickname: user.nickname } });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// ===== AI 작곡 API =====
app.post('/api/ai/compose', async (req, res) => {
  try {
    const { prompt, lyrics, duration = 30, temperature = 1.0, vocalStyle = 'female', engine = 'yiso-neural' } = req.body;

    // 1. Hugging Face 공개 MusicGen Space (무료 딥러닝 모델 + 한국어 자동 번역)
    if (engine === 'hf-musicgen') {
      try {
        let finalPrompt = (prompt || '').trim();

        // 한국어가 포함되어 있으면 영어로 자동 번역
        if (finalPrompt && /[ㄱ-ㅎㅏ-ㅣ가-힣]/.test(finalPrompt)) {
          try {
            const trRes = await fetch(
              `https://translate.googleapis.com/translate_a/single?client=gtx&sl=ko&tl=en&dt=t&q=${encodeURIComponent(finalPrompt)}`
            );
            if (trRes.ok) {
              const trData = await trRes.json();
              const translated = trData?.[0]?.map(item => item[0]).join('');
              if (translated) finalPrompt = translated;
            }
          } catch (trErr) {}
        }

        const { Client } = await import('@gradio/client');
        const spaceCandidates = ['facebook/MusicGen', 'fffiloni/musicgen-theme-music'];
        let client = null;
        for (const spaceId of spaceCandidates) {
          try {
            client = await Client.connect(spaceId, {
              hf_token: process.env.HF_TOKEN || undefined
            });
            console.log('[MusicGen] Connected to:', spaceId);
            break;
          } catch (e) {
            console.warn(`[MusicGen] Space connect failed (${spaceId}):`, e.message);
          }
        }
        if (!client) {
          return res.status(502).json({ error: '사용 가능한 무료 MusicGen Space가 없습니다.' });
        }

        const apiInfo = await client.view_api();
        const named = Object.keys(apiInfo?.named_endpoints || {});
        const unnamed = Object.keys(apiInfo?.unnamed_endpoints || {});
        const targetEndpoint = named[0] ?? (unnamed[0] !== undefined ? Number(unnamed[0]) : null);

        if (targetEndpoint === null) {
          return res.status(502).json({
            error: '현재 무료 MusicGen Space가 외부 호출을 지원하지 않습니다. Yiso Neural Engine을 사용해 주세요.'
          });
        }
        console.log('[MusicGen] Using endpoint:', targetEndpoint);

        const timeoutPromise = new Promise((_, reject) =>
          setTimeout(
            () => reject(new Error('무료 MusicGen 서버 대기 시간이 45초를 초과했습니다. 잠시 후 다시 시도해 주세요.')),
            45000
          )
        );

        const result = await Promise.race([
          client.predict(targetEndpoint, [
            finalPrompt || 'melodic pop music with synth and drums',
            null
          ]),
          timeoutPromise
        ]);

        const outputs = Array.isArray(result.data) ? result.data : [result.data];
        const audioItem = outputs.find(item =>
          (typeof item === 'string' && item.startsWith('http')) ||
          (item && typeof item === 'object' && item.url)
        );
        const audioUrl = typeof audioItem === 'string' ? audioItem : audioItem?.url;

        if (!audioUrl) {
          return res.status(502).json({ error: 'MusicGen Space에서 오디오 URL을 받지 못했습니다. 잠시 후 다시 시도해 주세요.' });
        }

        const audioRes = await fetch(audioUrl);
        if (!audioRes.ok) {
          return res.status(502).json({ error: '생성된 오디오 파일을 다운로드하지 못했습니다.' });
        }
        const contentType = audioRes.headers.get('content-type') || 'audio/wav';
        const arrayBuf = await audioRes.arrayBuffer();
        const base64Audio = `data:${contentType};base64,${Buffer.from(arrayBuf).toString('base64')}`;

        return res.json({
          mode: 'audio',
          audioData: base64Audio,
          engine: 'hf-musicgen',
          translatedPrompt: finalPrompt
        });
      } catch (spaceErr) {
        return res.status(502).json({
          error: `무료 MusicGen 서버 혼잡 또는 오류: ${(spaceErr?.message || '알 수 없는 오류').slice(0, 120)}`
        });
      }
    }
    
    // 2. Yiso Neural 확률 생성 엔진
    const composition = generateNeuralComposition(prompt, lyrics, Number(duration), Number(temperature), vocalStyle);
    res.json({ mode: 'neural-score', composition, engine: 'yiso-neural' });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// ===== SONGS / ONLINE / PROFILE / LIKES / COMMENTS API =====
app.get('/api/songs', async (req, res) => {
  try {
    const currentUserId = req.query.userId || null;
    const { data: songs, error } = await supabase
      .from('yiso_songs')
      .select('id, user_id, author_nickname, title, prompt, lyrics, duration, vocal_style, engine, audio_data, created_at')
      .order('created_at', { ascending: false })
      .limit(50);

    if (error) throw error;

    const { data: likes } = await supabase.from('yiso_likes').select('song_id, user_id');
    const { data: comments } = await supabase.from('yiso_comments').select('song_id');

    const enriched = (songs || []).map(song => {
      const songLikes = (likes || []).filter(l => l.song_id === song.id);
      const songComments = (comments || []).filter(c => c.song_id === song.id);
      return {
        ...song,
        likeCount: songLikes.length,
        likedByMe: currentUserId ? songLikes.some(l => l.user_id === currentUserId) : false,
        commentCount: songComments.length
      };
    });

    res.json({ songs: enriched });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.get('/api/songs/my', async (req, res) => {
  try {
    const { userId } = req.query;
    if (!userId) return res.json({ songs: [] });
    const { data, error } = await supabase
      .from('yiso_songs')
      .select('*')
      .eq('user_id', userId)
      .order('created_at', { ascending: false });
    if (error) throw error;
    res.json({ songs: data || [] });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post('/api/songs', async (req, res) => {
  try {
    const { userId, authorNickname, title, prompt, lyrics, duration, vocalStyle, engine, audioData } = req.body;
    if (!userId || !title || !audioData) {
      return res.status(400).json({ error: '필수 항목이 누락되었습니다.' });
    }
    const { data, error } = await supabase
      .from('yiso_songs')
      .insert([{
        user_id: userId,
        author_nickname: authorNickname,
        title: title.trim(),
        prompt: prompt || '',
        lyrics: lyrics || '',
        duration: Number(duration) || 30,
        vocal_style: vocalStyle || 'female',
        engine: engine || 'yiso-neural',
        audio_data: audioData
      }])
      .select()
      .single();

    if (error) throw error;
    res.json({ song: data });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.delete('/api/songs/:id', async (req, res) => {
  try {
    const { userId } = req.query;
    const { error } = await supabase
      .from('yiso_songs')
      .delete()
      .eq('id', req.params.id)
      .eq('user_id', userId);
    if (error) throw error;
    res.json({ ok: true });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post('/api/songs/:id/like', async (req, res) => {
  try {
    const { userId } = req.body;
    const songId = req.params.id;
    if (!userId) return res.status(401).json({ error: '로그인이 필요합니다.' });

    const { data: existing } = await supabase
      .from('yiso_likes')
      .select('id')
      .eq('song_id', songId)
      .eq('user_id', userId)
      .maybeSingle();

    if (existing) {
      await supabase.from('yiso_likes').delete().eq('id', existing.id);
      return res.json({ liked: false });
    } else {
      await supabase.from('yiso_likes').insert([{ song_id: songId, user_id: userId }]);
      return res.json({ liked: true });
    }
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.get('/api/songs/:id/comments', async (req, res) => {
  try {
    const { data, error } = await supabase
      .from('yiso_comments')
      .select('*')
      .eq('song_id', req.params.id)
      .order('created_at', { ascending: true });
    if (error) throw error;
    res.json({ comments: data || [] });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post('/api/songs/:id/comments', async (req, res) => {
  try {
    const { userId, authorNickname, content } = req.body;
    if (!userId || !content || !content.trim()) {
      return res.status(400).json({ error: '댓글 내용을 입력해 주세요.' });
    }
    const { data, error } = await supabase
      .from('yiso_comments')
      .insert([{
        song_id: req.params.id,
        user_id: userId,
        author_nickname: authorNickname,
        content: content.trim()
      }])
      .select()
      .single();
    if (error) throw error;
    res.json({ comment: data });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'index.html'));
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log(`Yiso server running on port ${PORT}`));
