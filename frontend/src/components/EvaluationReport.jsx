import {
  Radar,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  ResponsiveContainer
} from 'recharts'
import { useApp } from '../context/AppContext.jsx'

const DIM_KEYS = [
  ['concept_importance', 'Concept Importance'],
  ['understanding_depth', 'Understanding Depth'],
  ['contextual_specificity', 'Contextual Specificity'],
  ['discrimination_power', 'Discrimination Power'],
  ['cognitive_demand_match', 'Cognitive Demand Match']
]

const VERDICT_STYLE = {
  pass: 'text-pass border-pass/40 bg-pass/10',
  revise: 'text-warn border-warn/40 bg-warn/10',
  reject: 'text-fail border-fail/40 bg-fail/10'
}

export default function EvaluationReport() {
  const { state } = useApp()
  const quiz = state.quiz
  const report = quiz?.evaluation_report

  if (!report) {
    return (
      <div className="h-full flex items-center justify-center text-texts text-sm">
        No evaluation report — generate a quiz first.
      </div>
    )
  }

  const downloadPdf = () => {
    window.print()
  }

  return (
    <div className="h-full overflow-y-auto p-6">
      <div className="max-w-4xl mx-auto">
        <div className="bg-surface border border-bg rounded-lg p-5 mb-6">
          <div className="flex items-center justify-between flex-wrap gap-4">
            <div>
              <div className="text-xs uppercase tracking-wider text-texts">
                Overall Quiz Quality
              </div>
              <div className="text-4xl font-semibold mt-1">
                {report.overall_score?.toFixed(2) ?? '—'}
                <span className="text-sm text-texts ml-1">/ 5.00</span>
              </div>
            </div>
            <div className="flex gap-6 text-center">
              <div>
                <div className="text-2xl font-semibold text-pass">
                  {report.pass_count}
                </div>
                <div className="text-xs text-texts">Pass</div>
              </div>
              <div>
                <div className="text-2xl font-semibold text-warn">
                  {report.revise_count}
                </div>
                <div className="text-xs text-texts">Revised</div>
              </div>
              <div>
                <div className="text-2xl font-semibold text-fail">
                  {report.reject_count}
                </div>
                <div className="text-xs text-texts">Rejected</div>
              </div>
            </div>
          </div>
          <button
            onClick={downloadPdf}
            className="mt-4 px-3 py-1.5 text-xs bg-bg hover:bg-accent/20 border border-bg rounded no-print"
          >
            Download Quiz as PDF
          </button>
        </div>

        <div className="space-y-6">
          {report.per_question?.map((pq) => {
            const q = quiz.questions.find((x) => x.question_id === pq.question_id)
            if (!q) return null
            const chartData = DIM_KEYS.map(([k, label]) => ({
              dim: label,
              score: pq.dimensions?.[k]?.score || 0
            }))
            return (
              <div
                key={pq.question_id}
                className="bg-surface border border-bg rounded-lg p-5"
              >
                <div className="flex items-start justify-between gap-4 mb-3 flex-wrap">
                  <div className="flex-1 min-w-0">
                    <div className="text-xs font-mono text-texts mb-1">
                      Q{pq.question_id}
                    </div>
                    <div className="text-sm leading-relaxed">{q.question}</div>
                  </div>
                  <div
                    className={`px-3 py-1 rounded border text-xs font-semibold uppercase tracking-wider ${
                      VERDICT_STYLE[pq.verdict] || 'text-texts border-bg'
                    }`}
                  >
                    {pq.verdict} · {pq.aggregate?.toFixed(2)}
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4">
                  <div className="h-[260px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <RadarChart data={chartData}>
                        <PolarGrid stroke="#2a2e3d" />
                        <PolarAngleAxis
                          dataKey="dim"
                          tick={{ fontSize: 10, fill: '#8b8fa8' }}
                        />
                        <PolarRadiusAxis
                          domain={[0, 5]}
                          tick={{ fontSize: 9, fill: '#8b8fa8' }}
                        />
                        <Radar
                          dataKey="score"
                          stroke="#6c63ff"
                          fill="#6c63ff"
                          fillOpacity={0.35}
                        />
                      </RadarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="space-y-2">
                    {DIM_KEYS.map(([k, label]) => {
                      const d = pq.dimensions?.[k] || {}
                      const s = d.score || 0
                      const color =
                        s >= 4
                          ? 'text-pass'
                          : s >= 3
                          ? 'text-warn'
                          : 'text-fail'
                      return (
                        <div key={k} className="text-xs">
                          <div className="flex justify-between">
                            <span className="text-texts">{label}</span>
                            <span className={`font-mono ${color}`}>{s}/5</span>
                          </div>
                          {d.rationale && (
                            <div className="text-texts/70 mt-0.5 text-[11px] italic">
                              {d.rationale}
                            </div>
                          )}
                        </div>
                      )
                    })}
                  </div>
                </div>

                {pq.revision_history?.length > 0 && (
                  <details className="mt-4">
                    <summary className="text-xs text-texts cursor-pointer hover:text-textp">
                      Revision history ({pq.revision_history.length})
                    </summary>
                    <div className="mt-2 space-y-2">
                      {pq.revision_history.map((h, i) => (
                        <div
                          key={i}
                          className="text-xs bg-bg rounded p-3 space-y-1"
                        >
                          <div className="text-texts">
                            Cycle {i + 1} · Aggregate{' '}
                            {h.score?.toFixed?.(2) ?? h.score}
                          </div>
                          <div className="text-warn text-[11px] italic">
                            {h.feedback}
                          </div>
                          {h.original?.question && (
                            <div className="text-texts/70 mt-1">
                              <span className="text-[10px] uppercase tracking-wider">
                                Previous:
                              </span>{' '}
                              {h.original.question}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  </details>
                )}
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}
