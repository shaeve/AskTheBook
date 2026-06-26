import { useRef, useState } from 'react'
import { uploadBook, generateQuiz } from '../api.js'
import { useApp } from '../context/AppContext.jsx'

export default function UploadPanel() {
  const { state, update } = useApp()
  const fileInput = useRef(null)
  const [progress, setProgress] = useState(0)
  const [status, setStatus] = useState('')
  const [dragOver, setDragOver] = useState(false)
  const [error, setError] = useState('')

  const handleFile = async (file) => {
    if (!file) return
    setError('')
    setStatus('Uploading...')
    setProgress(0)
    try {
      const result = await uploadBook(file, (p) => {
        setProgress(p)
        if (p < 100) setStatus('Uploading...')
        else setStatus('Parsing → Chunking → Embedding...')
      })
      setStatus('Ready')
      update({
        book: result,
        activeChapter: result.chapters?.[0]?.number ?? null,
        chat: { messages: [], sessionId: null },
        quiz: null,
        studentAnswers: {}
      })
    } catch (e) {
      setError(e.message)
      setStatus('')
    }
  }

  const onDrop = (e) => {
    e.preventDefault()
    setDragOver(false)
    handleFile(e.dataTransfer.files?.[0])
  }

  const runQuiz = async (chapterNumber) => {
    update({
      activeTab: 'quiz',
      quiz: { status: 'generating', chapter: chapterNumber }
    })
    try {
      const quiz = await generateQuiz({
        book_id: state.book.book_id,
        chapter: chapterNumber,
        count: 10
      })
      update({ quiz, studentAnswers: {} })
    } catch (e) {
      update({
        quiz: { status: 'error', error: e.message, chapter: chapterNumber }
      })
    }
  }

  return (
    <div className="flex-1 flex flex-col p-4 overflow-y-auto">
      <h1 className="text-lg font-semibold mb-4 flex items-center gap-2">
        <span className="text-accent text-xl">📖</span>
        Book Professor
      </h1>

      <div
        onDragOver={(e) => {
          e.preventDefault()
          setDragOver(true)
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
        onClick={() => fileInput.current?.click()}
        className={`border-2 border-dashed rounded-lg p-4 text-center cursor-pointer transition-colors ${
          dragOver
            ? 'border-accent bg-accent/5'
            : 'border-bg hover:border-accent/50'
        }`}
      >
        <input
          ref={fileInput}
          type="file"
          accept=".pdf,.docx,.txt"
          className="hidden"
          onChange={(e) => handleFile(e.target.files?.[0])}
        />
        <div className="text-texts text-sm">
          Drop a PDF, DOCX, or TXT
          <br />
          <span className="text-xs">or click to browse</span>
        </div>
      </div>

      {status && (
        <div className="mt-3 text-xs text-texts">
          <div>{status}</div>
          {progress > 0 && progress < 100 && (
            <div className="w-full bg-bg rounded h-1 mt-1 overflow-hidden">
              <div
                className="bg-accent h-1 transition-all"
                style={{ width: `${progress}%` }}
              />
            </div>
          )}
        </div>
      )}
      {error && <div className="text-xs text-fail mt-2">{error}</div>}

      {state.book?.book_summary && (
        <div className="mt-6 border-t border-bg pt-4">
          <div className="text-sm font-semibold">
            {state.book.book_summary.title}
          </div>
          <div className="text-xs text-texts">
            {state.book.book_summary.author}
          </div>
          <div className="mt-2 inline-block px-2 py-0.5 rounded-full text-xs bg-accent/20 text-accent">
            {state.book.book_summary.domain}
          </div>
          <div className="text-xs text-texts mt-1">
            {state.book.book_summary.academic_level}
          </div>
          {state.book.book_summary.key_themes?.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-1">
              {state.book.book_summary.key_themes.map((t, i) => (
                <span
                  key={i}
                  className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-bg text-texts"
                >
                  {t}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {state.book?.chapters?.length > 0 && (
        <div className="mt-4 border-t border-bg pt-4">
          <div className="text-xs uppercase tracking-wider text-texts mb-2">
            Chapters
          </div>
          <ul className="space-y-1 text-sm">
            {state.book.chapters.map((ch) => (
              <li key={ch.number} className="group">
                <div className="flex items-center justify-between gap-1">
                  <button
                    onClick={() => update({ activeChapter: ch.number })}
                    className={`flex-1 text-left px-2 py-1.5 rounded transition-colors text-xs leading-snug ${
                      state.activeChapter === ch.number
                        ? 'bg-accent/20 text-textp'
                        : 'text-texts hover:bg-bg hover:text-textp'
                    }`}
                  >
                    <span className="font-mono opacity-50 mr-1">
                      {ch.number}.
                    </span>
                    {ch.title}
                  </button>
                  <button
                    onClick={(e) => {
                      e.stopPropagation()
                      runQuiz(ch.number)
                    }}
                    className="text-[10px] px-2 py-1 rounded bg-bg hover:bg-accent/30 text-texts hover:text-textp transition-colors opacity-0 group-hover:opacity-100"
                    title="Generate quiz"
                  >
                    Quiz
                  </button>
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
