import { useState } from 'react'
import { checkAnswer } from '../api.js'
import { useApp } from '../context/AppContext.jsx'

const TYPE_COLORS = {
  conceptual: 'bg-blue-500/20 text-blue-300',
  application: 'bg-purple-500/20 text-purple-300',
  synthesis: 'bg-pink-500/20 text-pink-300'
}

const TYPE_BAR = {
  conceptual: 'bg-blue-500',
  application: 'bg-purple-500',
  synthesis: 'bg-pink-500'
}

export default function QuizPanel() {
  const { state, update } = useApp()
  const [busy, setBusy] = useState({})

  if (!state.quiz) {
    return (
      <div className="h-full flex items-center justify-center text-texts text-sm">
        Generate a quiz from a chapter in the sidebar.
      </div>
    )
  }
  if (state.quiz.status === 'generating') {
    return (
      <div className="h-full flex items-center justify-center text-texts">
        <div className="text-center">
          <div className="animate-pulse">
            Generating quiz for Chapter {state.quiz.chapter}…
          </div>
          <div className="text-xs mt-2">
            Extracting concepts → drafting questions → evaluating quality
          </div>
        </div>
      </div>
    )
  }
  if (state.quiz.status === 'error') {
    return <div className="p-6 text-fail">Error: {state.quiz.error}</div>
  }

  const { questions, type_breakdown, chapter, chapter_title } = state.quiz
  const total = questions.length

  const setAnswer = (qid, patch) => {
    update({
      studentAnswers: {
        ...state.studentAnswers,
        [qid]: { ...(state.studentAnswers[qid] || {}), ...patch }
      }
    })
  }

  const submitAnswer = async (q) => {
    const ans = state.studentAnswers[q.question_id]
    if (!ans?.answer?.trim()) return
    setBusy((b) => ({ ...b, [q.question_id]: true }))
    try {
      const result = await checkAnswer({
        quiz_id: state.quiz.quiz_id,
        question_id: q.question_id,
        student_answer: ans.answer
      })
      setAnswer(q.question_id, {
        verdict: result.verdict,
        explanation: result.explanation,
        model_answer: result.model_answer,
        chapter_ref: result.chapter_ref
      })
    } catch (e) {
      setAnswer(q.question_id, { verdict: 'error', explanation: e.message })
    } finally {
      setBusy((b) => ({ ...b, [q.question_id]: false }))
    }
  }

  return (
    <div className="h-full overflow-y-auto p-6">
      <div className="max-w-3xl mx-auto">
        <h2 className="text-xl font-semibold mb-1">
          Quiz — Chapter {chapter}: {chapter_title}
        </h2>
        <div className="text-texts text-sm mb-3">{total} questions</div>

        <div className="flex h-2 rounded overflow-hidden mb-3 bg-bg">
          {['conceptual', 'application', 'synthesis'].map((t) => {
            const n = type_breakdown?.[t] || 0
            const pct = total ? (n / total) * 100 : 0
            return (
              <div
                key={t}
                className={TYPE_BAR[t]}
                style={{ width: `${pct}%` }}
                title={`${t}: ${n}`}
              />
            )
          })}
        </div>
        <div className="flex gap-4 text-xs text-texts mb-6">
          <span className="flex items-center gap-1">
            <span className="w-2 h-2 rounded-full bg-blue-500" /> Conceptual:{' '}
            {type_breakdown?.conceptual || 0}
          </span>
          <span className="flex items-center gap-1">
            <span className="w-2 h-2 rounded-full bg-purple-500" /> Application:{' '}
            {type_breakdown?.application || 0}
          </span>
          <span className="flex items-center gap-1">
            <span className="w-2 h-2 rounded-full bg-pink-500" /> Synthesis:{' '}
            {type_breakdown?.synthesis || 0}
          </span>
        </div>

        <div className="space-y-4">
          {questions.map((q) => {
            const ans = state.studentAnswers[q.question_id] || {}
            return (
              <div
                key={q.question_id}
                className="bg-surface border border-bg rounded-lg p-5"
              >
                <div className="flex items-center gap-2 mb-3 flex-wrap">
                  <span className="text-xs font-mono text-texts">
                    Q{q.question_id}
                  </span>
                  <span
                    className={`text-[10px] uppercase tracking-wider px-2 py-0.5 rounded ${
                      TYPE_COLORS[q.type] || ''
                    }`}
                  >
                    {q.type}
                  </span>
                  <span className="text-[10px] text-texts font-mono">
                    {q.bloom_level}
                  </span>
                  {q.target_concepts?.map((c, i) => (
                    <span
                      key={i}
                      className="text-[10px] text-texts/70 italic"
                    >
                      · {c}
                    </span>
                  ))}
                </div>

                <div className="text-sm leading-relaxed whitespace-pre-wrap mb-3">
                  {q.question}
                </div>

                {q.hint && (
                  <details className="mb-3">
                    <summary className="text-xs text-texts cursor-pointer hover:text-textp">
                      Show hint
                    </summary>
                    <div className="text-xs text-texts mt-1 pl-3 border-l-2 border-bg">
                      {q.hint}
                    </div>
                  </details>
                )}

                <textarea
                  value={ans.answer || ''}
                  onChange={(e) =>
                    setAnswer(q.question_id, { answer: e.target.value })
                  }
                  rows={3}
                  placeholder="Your answer..."
                  className="w-full bg-bg border border-bg rounded p-2 text-sm resize-none focus:outline-none focus:border-accent"
                />

                <div className="flex items-center gap-3 mt-2">
                  <button
                    onClick={() => submitAnswer(q)}
                    disabled={busy[q.question_id] || !ans.answer?.trim()}
                    className="px-3 py-1.5 text-xs bg-accent hover:bg-accent/90 text-white rounded disabled:opacity-30"
                  >
                    {busy[q.question_id] ? 'Checking...' : 'Check Answer'}
                  </button>
                  {ans.verdict && (
                    <span
                      className={`text-xs font-medium ${
                        ans.verdict === 'correct'
                          ? 'text-pass'
                          : ans.verdict === 'partial'
                          ? 'text-warn'
                          : 'text-fail'
                      }`}
                    >
                      {ans.verdict === 'correct' && '✅ Correct'}
                      {ans.verdict === 'partial' && '🔄 Partial'}
                      {ans.verdict === 'incorrect' && '❌ Incorrect'}
                      {ans.verdict === 'error' && '⚠️ Error'}
                    </span>
                  )}
                </div>

                {ans.explanation && (
                  <div className="mt-3 p-3 bg-bg rounded text-xs space-y-2">
                    <div className="text-texts">{ans.explanation}</div>
                    {ans.model_answer && (
                      <div>
                        <div className="text-[10px] uppercase tracking-wider text-texts mt-2">
                          Model answer
                        </div>
                        <div className="text-textp text-xs whitespace-pre-wrap">
                          {ans.model_answer}
                        </div>
                      </div>
                    )}
                    {ans.chapter_ref && (
                      <div className="font-mono text-[10px] text-texts">
                        📍 {ans.chapter_ref}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )
          })}
        </div>

        <div className="mt-6 flex justify-end">
          <button
            onClick={() => update({ activeTab: 'eval' })}
            className="px-4 py-2 bg-surface border border-bg hover:border-accent text-sm rounded"
          >
            See Evaluation Report →
          </button>
        </div>
      </div>
    </div>
  )
}
