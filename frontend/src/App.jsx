import UploadPanel from './components/UploadPanel.jsx'
import ChatPanel from './components/ChatPanel.jsx'
import QuizPanel from './components/QuizPanel.jsx'
import EvaluationReport from './components/EvaluationReport.jsx'
import TabSwitcher from './components/TabSwitcher.jsx'
import { useApp } from './context/AppContext.jsx'

export default function App() {
  const { state } = useApp()

  return (
    <div className="h-screen flex bg-bg text-textp">
      <aside className="w-[260px] shrink-0 bg-surface border-r border-bg flex flex-col">
        <UploadPanel />
      </aside>

      <main className="flex-1 flex flex-col min-w-0">
        <TabSwitcher />
        <div className="flex-1 overflow-hidden">
          {state.activeTab === 'chat' && <ChatPanel />}
          {state.activeTab === 'quiz' && <QuizPanel />}
          {state.activeTab === 'eval' && <EvaluationReport />}
        </div>
      </main>
    </div>
  )
}
