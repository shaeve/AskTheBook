import { useEffect, useRef, useState } from 'react'
import { chat, suggestQuestions } from '../api.js'
import { useApp } from '../context/AppContext.jsx'

export default function ChatPanel() {
  const { state, update } = useApp()
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [suggestions, setSuggestions] = useState([])
  const endRef = useRef(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [state.chat.messages])

  useEffect(() => {
    if (!state.book) return
    suggestQuestions({
      book_id: state.book.book_id,
      chapter: state.activeChapter
    })
      .then((r) => setSuggestions(r.suggestions || []))
      .catch(() => setSuggestions([]))
  }, [state.book?.book_id, state.activeChapter])

  const send = async (msgOverride) => {
    const text = (msgOverride ?? input).trim()
    if (!text || busy || !state.book) return
    setBusy(true)
    setInput('')

    const userMsg = { role: 'student', content: text }
    const baseMessages = [...state.chat.messages, userMsg]
    update({ chat: { ...state.chat, messages: baseMessages } })

    try {
      const res = await chat({
        book_id: state.book.book_id,
        message: text,
        session_id: state.chat.sessionId,
        chapter: state.activeChapter
      })
      const profMsg = {
        role: 'professor',
        content: res.answer,
        citations: res.citations
      }
      update({
        chat: {
          sessionId: res.session_id,
          messages: [...baseMessages, profMsg]
        }
      })
    } catch (e) {
      update({
        chat: {
          ...state.chat,
          messages: [
            ...baseMessages,
            { role: 'professor', content: `[Error: ${e.message}]` }
          ]
        }
      })
    } finally {
      setBusy(false)
    }
  }

  if (!state.book) {
    return (
      <div className="h-full flex items-center justify-center text-texts">
        <div className="text-center">
          <div className="text-2xl mb-2">📖</div>
          <div>Upload a book to begin</div>
        </div>
      </div>
    )
  }

  return (
    <div className="h-full flex flex-col">
      <div className="flex-1 overflow-y-auto p-6 space-y-4">
        {state.chat.messages.length === 0 && (
          <div className="text-texts text-sm">
            Ask anything about{' '}
            <span className="text-textp">{state.book.book_summary.title}</span>
            {state.activeChapter && (
              <> (currently scoped to Chapter {state.activeChapter})</>
            )}
          </div>
        )}

        {state.chat.messages.map((m, i) => (
          <div
            key={i}
            className={`flex ${
              m.role === 'student' ? 'justify-end' : 'justify-start'
            }`}
          >
            <div
              className={`max-w-2xl rounded-lg px-4 py-3 ${
                m.role === 'student'
                  ? 'bg-accent/20 text-textp'
                  : 'bg-surface text-textp border border-bg'
              }`}
            >
              <div className="text-xs text-texts mb-1 font-semibold uppercase tracking-wider">
                {m.role === 'student' ? 'You' : 'Professor'}
              </div>
              <div className="whitespace-pre-wrap text-sm leading-relaxed">
                {m.content}
              </div>
              {m.citations?.length > 0 && (
                <div className="mt-2 flex flex-wrap gap-1">
                  {m.citations.map((c, j) => (
                    <button
                      key={j}
                      onClick={() => update({ activeChapter: c.chapter })}
                      className="text-[10px] font-mono px-2 py-0.5 rounded bg-bg text-texts hover:bg-accent/20 hover:text-textp transition-colors"
                      title={`Jump to Chapter ${c.chapter}`}
                    >
                      Ch.{c.chapter}
                      {c.title ? ` — ${c.title}` : ''}
                      {c.page ? ` (p.${c.page})` : ''}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        ))}

        {busy && (
          <div className="text-texts text-sm italic">Professor is thinking…</div>
        )}
        <div ref={endRef} />
      </div>

      {suggestions.length > 0 && state.chat.messages.length === 0 && (
        <div className="px-6 pb-2 flex gap-2 flex-wrap">
          {suggestions.map((s, i) => (
            <button
              key={i}
              onClick={() => send(s)}
              className="text-xs px-3 py-1.5 rounded-full bg-surface hover:bg-accent/20 text-texts hover:text-textp border border-bg transition-colors text-left max-w-md"
            >
              {s}
            </button>
          ))}
        </div>
      )}

      <div className="border-t border-bg bg-surface p-4">
        <div className="flex gap-2">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                send()
              }
            }}
            rows={2}
            placeholder="Ask the Professor..."
            className="flex-1 bg-bg border border-bg rounded-lg px-3 py-2 text-sm resize-none focus:outline-none focus:border-accent"
          />
          <button
            onClick={() => send()}
            disabled={busy || !input.trim()}
            className="px-4 py-2 bg-accent hover:bg-accent/90 text-white rounded-lg text-sm font-medium disabled:opacity-30 disabled:cursor-not-allowed"
          >
            Send
          </button>
        </div>
      </div>
    </div>
  )
}
