import React, { useEffect, useRef, useState } from 'react';
import {
  Bot,
  Send,
  Loader2,
  Wrench,
  BookOpen,
  ListChecks,
  Clock,
  ShieldAlert,
  Layers,
  Gauge,
  MessageSquare,
  PenLine,
  Tag,
  Eye,
  HelpCircle,
  CheckCircle2,
  CircleOff,
  Sparkles,
} from 'lucide-react';

const EXAMPLE_REQUESTS = {
  review:
    'Analiza esta reseña: el hotel superó todas nuestras expectativas, las habitaciones muy amplias y el personal muy atento y educado.',
  reply:
    'Redactá una respuesta para esta reseña: el wifi no funcionaba y la habitación olía a humedad.',
  aspects:
    '¿De qué temas se queja esta reseña: la habitación olía a humedad y no nos cambiaron las sábanas.',
  explain:
    '¿Por qué la clasificó como negativa esta reseña: pésima atención en recepción y no volvería jamás.',
  documentary: '¿Qué protocolo aplico cuando un huésped reporta fallas de wifi en la habitación?',
  incomplete: 'Necesito el análisis de sentimiento de una reseña.',
  outOfScope: 'Quiero reservar una habitación doble para el próximo fin de semana.',
};

const EXAMPLE_CARDS = [
  {
    label: 'Analizar reseña',
    hint: 'polaridad y confianza reales',
    icon: MessageSquare,
    message: EXAMPLE_REQUESTS.review,
    color: 'text-indigo-300 border-indigo-500/30 hover:bg-indigo-950/30',
  },
  {
    label: 'Responder al huésped',
    hint: 'redacta la réplica pública',
    icon: PenLine,
    message: EXAMPLE_REQUESTS.reply,
    color: 'text-blue-300 border-blue-500/30 hover:bg-blue-950/30',
  },
  {
    label: 'Detectar temas',
    hint: 'limpieza, wifi, ruido…',
    icon: Tag,
    message: EXAMPLE_REQUESTS.aspects,
    color: 'text-emerald-300 border-emerald-500/30 hover:bg-emerald-950/30',
  },
  {
    label: 'Consultar el manual',
    hint: 'procedimientos con cita',
    icon: BookOpen,
    message: EXAMPLE_REQUESTS.documentary,
    color: 'text-amber-300 border-amber-500/30 hover:bg-amber-950/30',
  },
  {
    label: 'Explicar la clasificación',
    hint: 'cómo decidió el pipeline',
    icon: Eye,
    message: EXAMPLE_REQUESTS.explain,
    color: 'text-cyan-300 border-cyan-500/30 hover:bg-cyan-950/30',
  },
  {
    label: 'Caso límite',
    hint: 'incompleta / fuera de alcance',
    icon: HelpCircle,
    message: EXAMPLE_REQUESTS.incomplete,
    color: 'text-rose-300 border-rose-500/30 hover:bg-rose-950/30',
  },
];

const INTENT_LABELS = {
  analisis_resena: 'Análisis de reseña',
  analisis_lote: 'Análisis por lote',
  consulta_documental: 'Consulta documental',
  estado_servicio: 'Estado del servicio',
  responder_resena: 'Respuesta al huésped',
  analizar_aspectos: 'Detección de temas',
  explicar_clasificacion: 'Explicación de la clasificación',
  solicitud_incompleta: 'Información pendiente',
  fuera_de_alcance: 'Fuera del alcance',
};

export default function AgentConsole({ onShowFeedback }) {
  const [agentInfo, setAgentInfo] = useState(null);
  const [message, setMessage] = useState('');
  const [conversation, setConversation] = useState([]);
  const [loading, setLoading] = useState(false);
  const conversationEndRef = useRef(null);

  // Las capacidades del agente (patrones, herramientas y límites) se solicitan al
  // backend para no duplicar en la interfaz lo definido en src/config.py.
  useEffect(() => {
    let isMounted = true;

    async function fetchAgentInfo() {
      try {
        const response = await fetch('/api/agent/info');
        if (!response.ok) return;
        const data = await response.json();
        if (isMounted) setAgentInfo(data);
      } catch (error) {
        // Sin información remota la consola sigue operativa con valores mínimos
      }
    }

    fetchAgentInfo();
    return () => {
      isMounted = false;
    };
  }, []);

  useEffect(() => {
    conversationEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [conversation, loading]);

  const handleSend = async (overrideMessage) => {
    const pendingMessage = (overrideMessage ?? message).trim();
    if (!pendingMessage) {
      onShowFeedback({
        type: 'warning',
        title: 'Solicitud requerida',
        message: 'Escribe una solicitud para que el agente pueda decidir la ruta a seguir.',
      });
      return;
    }

    setConversation((previous) => [...previous, { role: 'user', content: pendingMessage }]);
    setMessage('');
    setLoading(true);

    try {
      const response = await fetch('/api/agent/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: pendingMessage }),
      });

      if (!response.ok) {
        const errorJson = await response.json().catch(() => ({}));
        throw new Error(errorJson.detail || `Error en la solicitud HTTP ${response.status}`);
      }

      const data = await response.json();
      setConversation((previous) => [...previous, { role: 'agent', content: data.answer, meta: data }]);

      if (data.error) {
        onShowFeedback({
          type: 'warning',
          title: 'Ejecución con incidencias',
          message: data.error,
          details: `run_id: ${data.run_id}`,
        });
      }
    } catch (error) {
      setConversation((previous) => [
        ...previous,
        {
          role: 'agent',
          content: 'No fue posible ejecutar el agente. Revisa la configuración del modelo de lenguaje y el estado del servicio.',
          meta: null,
        },
      ]);
      onShowFeedback({
        type: 'error',
        title: 'Error del agente',
        message: error.message || 'No se pudo comunicar con el agente.',
      });
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
      handleSend();
    }
  };

  const renderAgentMessage = (entry, index) => {
    const meta = entry.meta;

    return (
      <div key={index} className="flex items-start gap-3">
        <div className="w-8 h-8 rounded-lg bg-indigo-600/20 border border-indigo-500/30 flex items-center justify-center flex-shrink-0">
          <Bot className="w-4 h-4 text-indigo-300" />
        </div>
        <div className="flex-1 space-y-3 bg-slate-900 border border-slate-800 rounded-2xl p-4">
          {meta && (
            <div className="flex items-center flex-wrap gap-2">
              <span className="px-2.5 py-1 rounded-full bg-indigo-500/10 text-indigo-200 border border-indigo-500/20 text-[11px] font-semibold">
                {INTENT_LABELS[meta.intent] || meta.intent}
              </span>
              <span className="text-[11px] text-slate-400">{meta.route_label}</span>
            </div>
          )}

          <p className="text-[15px] text-slate-100 leading-relaxed whitespace-pre-line">
            {entry.content}
          </p>

          {meta?.requires_more_info && meta?.missing_fields?.length > 0 && (
            <div className="p-3 rounded-xl bg-amber-950/30 border border-amber-900/50 text-[11px] text-amber-300 space-y-1">
              <p className="font-semibold uppercase tracking-wider">Datos faltantes</p>
              <ul className="list-disc list-inside space-y-0.5">
                {meta.missing_fields.map((field, position) => (
                  <li key={position}>{field}</li>
                ))}
              </ul>
            </div>
          )}

          {meta?.prediction && (
            <div className="grid grid-cols-3 gap-2 text-center">
              <div className="p-2 rounded-xl bg-slate-950 border border-slate-800">
                <span className="block text-[10px] uppercase text-slate-500 font-semibold">Polaridad</span>
                <span className="text-sm font-semibold text-slate-100">
                  {meta.prediction.sentiment_label}
                </span>
              </div>
              <div className="p-2 rounded-xl bg-slate-950 border border-slate-800">
                <span className="block text-[10px] uppercase text-slate-500 font-semibold">Confianza</span>
                <span className="text-sm font-semibold text-slate-100">
                  {(meta.prediction.confidence * 100).toFixed(2)}%
                </span>
              </div>
              <div className="p-2 rounded-xl bg-slate-950 border border-slate-800">
                <span className="block text-[10px] uppercase text-slate-500 font-semibold">Prob. positiva</span>
                <span className="text-sm font-semibold text-slate-100">
                  {(meta.prediction.probability_positive * 100).toFixed(2)}%
                </span>
              </div>
            </div>
          )}
          {meta && (
            <details className="group">
              <summary className="cursor-pointer text-[11px] text-slate-500 hover:text-slate-300 inline-flex items-center gap-1.5 select-none">
                <Eye className="w-3.5 h-3.5 text-indigo-400" />
                Ver detalles técnicos
                <span className="font-mono text-slate-600">
                  · {meta.tool_calls} herramienta(s) · {meta.llm_calls} llamadas al LLM ·{' '}
                  {Math.round(meta.total_latency_ms)} ms
                </span>
              </summary>
              <div className="mt-2 space-y-3">
                <div className="text-[10px] font-mono text-slate-500 break-all">
                  run_id {meta.run_id}
                </div>

                {meta.citations?.length > 0 && (
                  <div className="space-y-1.5">
                    <p className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold flex items-center gap-1.5">
                      <BookOpen className="w-3 h-3" /> Fuentes del manual
                    </p>
                    {meta.citations.map((citation, position) => (
                      <div
                        key={position}
                        className="p-2.5 rounded-xl bg-slate-950 border border-slate-800 text-[11px] text-slate-400 space-y-1"
                      >
                        <p className="text-slate-300 font-medium">
                          {citation.document} · {citation.section}
                        </p>
                        <p className="leading-relaxed">{citation.snippet}</p>
                      </div>
                    ))}
                  </div>
                )}

                {meta.tool_executions?.length > 0 && (
                  <div className="space-y-1.5">
                    <p className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold flex items-center gap-1.5">
                      <Wrench className="w-3 h-3" /> Herramientas ejecutadas
                    </p>
                    {meta.tool_executions.map((tool) => (
                      <div
                        key={tool.step}
                        className={`p-2.5 rounded-xl border text-[11px] font-mono flex items-start justify-between gap-3 ${
                          tool.status === 'ok'
                            ? 'bg-slate-950 border-slate-800 text-slate-400'
                            : 'bg-rose-950/30 border-rose-900/50 text-rose-300'
                        }`}
                      >
                        <span className="break-all">{tool.tool_name}</span>
                        <span className="text-right whitespace-nowrap">
                          {tool.status} · {Math.round(tool.latency_ms)} ms
                        </span>
                      </div>
                    ))}
                  </div>
                )}

                {meta.trace?.length > 0 && (
                  <div className="space-y-1.5">
                    <p className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold flex items-center gap-1.5">
                      <Layers className="w-3 h-3" /> Traza de la ejecución
                    </p>
                    <ol className="space-y-1.5">
                      {meta.trace.map((step) => (
                        <li
                          key={step.step}
                          className="p-2 rounded-lg bg-slate-950 border border-slate-800 text-[11px]"
                        >
                          <span className="font-mono text-slate-400">
                            {step.step}. {step.pattern}
                          </span>
                          <span className="text-slate-300"> · {step.name}</span>
                          <p className="text-slate-500 mt-0.5 leading-relaxed">{step.detail}</p>
                        </li>
                      ))}
                    </ol>
                  </div>
                )}
              </div>
            </details>
          )}
        </div>
      </div>
    );
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      <div className="lg:col-span-7 space-y-4">
        <div className="bg-slate-900 border border-slate-800 p-5 rounded-2xl shadow-xl space-y-3">
          <div className="flex items-start justify-between flex-wrap gap-3">
            <div className="space-y-1">
              <h2 className="text-base font-bold text-white flex items-center gap-2">
                <Bot className="w-5 h-5 text-indigo-400" />
                Agente de Reputación Hotelera
              </h2>
              <p className="text-xs text-slate-400 max-w-lg leading-relaxed">
                Escribí en lenguaje natural. El agente decide la ruta, ejecuta el clasificador real
                del primer parcial y devuelve la respuesta con su traza.
              </p>
            </div>
            {agentInfo && (
              <span
                className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-[11px] font-medium border ${
                  agentInfo.llm_configured
                    ? 'bg-emerald-950/60 border-emerald-800 text-emerald-300'
                    : 'bg-amber-950/60 border-amber-800 text-amber-300'
                }`}
              >
                {agentInfo.llm_configured ? (
                  <CheckCircle2 className="w-3.5 h-3.5" />
                ) : (
                  <CircleOff className="w-3.5 h-3.5" />
                )}
                {agentInfo.llm_configured ? 'Modelo en línea' : 'Modelo no configurado'} ·{' '}
                {agentInfo.llm_model}
              </span>
            )}
          </div>
          {agentInfo && !agentInfo.llm_configured && (
            <div className="p-3 rounded-xl bg-amber-950/30 border border-amber-900/50 text-[11px] text-amber-300 flex items-start gap-2">
              <ShieldAlert className="w-4 h-4 flex-shrink-0" />
              <span>
                El modelo de lenguaje no está configurado. Defina SENTIX_LLM_API_KEY en el archivo
                .env para habilitar el razonamiento del agente.
              </span>
            </div>
          )}
        </div>

        <div className="bg-slate-950 border border-slate-800 rounded-2xl p-4 h-[30rem] overflow-y-auto space-y-4">
          {conversation.length === 0 && !loading && (
            <div className="h-full flex flex-col justify-center gap-4">
              <div className="text-center space-y-1">
                <h3 className="text-sm font-semibold text-slate-200 flex items-center justify-center gap-2">
                  <Sparkles className="w-4 h-4 text-indigo-400" /> ¿Qué querés hacer?
                </h3>
                <p className="text-xs text-slate-500">Tocá una opción y mirá cómo responde el agente.</p>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {EXAMPLE_CARDS.map((card) => {
                  const CardIcon = card.icon;
                  return (
                    <button
                      key={card.label}
                      type="button"
                      onClick={() => handleSend(card.message)}
                      className={`text-left p-4 rounded-xl bg-slate-900 border transition ${card.color}`}
                    >
                      <div className="flex items-center gap-2.5">
                        <CardIcon className="w-4 h-4 flex-shrink-0" />
                        <span className="text-sm font-semibold text-slate-100">{card.label}</span>
                      </div>
                      <p className="text-[11px] text-slate-400 mt-1">{card.hint}</p>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {conversation.map((entry, index) =>
            entry.role === 'user' ? (
              <div key={index} className="flex justify-end">
                <div className="max-w-[85%] bg-indigo-600 text-white text-sm rounded-2xl rounded-br-md px-4 py-2.5 leading-relaxed">
                  {entry.content}
                </div>
              </div>
            ) : (
              renderAgentMessage(entry, index)
            )
          )}

          {loading && (
            <div className="flex items-center gap-2 text-xs text-slate-500 pl-11">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              <span>El agente está decidiendo la ruta y ejecutando herramientas...</span>
            </div>
          )}
          <div ref={conversationEndRef} />
        </div>

        <div className="bg-slate-900 border border-slate-800 p-4 rounded-2xl space-y-3">
          <textarea
            rows={2}
            value={message}
            onChange={(event) => setMessage(event.target.value)}
            onKeyDown={handleKeyDown}
            maxLength={agentInfo?.limits?.max_message_length ?? 2000}
            placeholder="Ejemplo: analiza esta reseña y dime qué acción tomar con el huésped..."
            className="w-full bg-slate-950 border border-slate-800 rounded-xl p-3 text-sm text-slate-100 placeholder-slate-600 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent transition resize-none leading-relaxed"
          />
          <div className="flex items-center justify-between">
            <p className="text-[11px] text-slate-500 hidden sm:block">
              Presiona{' '}
              <kbd className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700 font-mono text-[10px]">
                Ctrl
              </kbd>{' '}
              +{' '}
              <kbd className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700 font-mono text-[10px]">
                Enter
              </kbd>
            </p>
            <button
              type="button"
              onClick={() => handleSend()}
              disabled={loading}
              className="px-5 py-2 bg-indigo-600 hover:bg-indigo-500 text-white font-medium text-xs rounded-xl shadow-lg shadow-indigo-600/20 transition flex items-center gap-2 disabled:opacity-50"
            >
              {loading ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Send className="w-3.5 h-3.5" />
              )}
              <span>{loading ? 'Ejecutando...' : 'Enviar al agente'}</span>
            </button>
          </div>
        </div>
      </div>

      <aside className="lg:col-span-5 space-y-4">
        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 space-y-2">
          <h3 className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-2">
            <Layers className="w-3.5 h-3.5 text-indigo-400" /> Patrones implementados
          </h3>
          <ul className="space-y-1.5 text-[11px] text-slate-400">
            {(agentInfo?.patterns || []).map((pattern, position) => (
              <li key={position} className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                {pattern}
              </li>
            ))}
          </ul>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 space-y-2">
          <h3 className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-2">
            <Wrench className="w-3.5 h-3.5 text-indigo-400" /> Herramientas disponibles
          </h3>
          <ul className="space-y-1.5 text-[11px] text-slate-400">
            {(agentInfo?.tools || []).map((tool) => (
              <li
                key={tool.name}
                className="p-2 rounded-lg bg-slate-950 border border-slate-800 space-y-0.5"
              >
                <p className="font-mono text-slate-300">{tool.name}</p>
                <p className="leading-relaxed">{tool.description}</p>
              </li>
            ))}
          </ul>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 space-y-2">
          <h3 className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-2">
            <Gauge className="w-3.5 h-3.5 text-indigo-400" /> Límites y registro
          </h3>
          <ul className="space-y-1.5 text-[11px] text-slate-400">
            <li className="flex items-center justify-between p-2 rounded-lg bg-slate-950 border border-slate-800">
              <span className="flex items-center gap-1.5">
                <ListChecks className="w-3 h-3" /> Llamadas al modelo por solicitud
              </span>
              <span className="font-mono text-slate-300">
                {agentInfo?.limits?.max_llm_calls ?? '-'}
              </span>
            </li>
            <li className="flex items-center justify-between p-2 rounded-lg bg-slate-950 border border-slate-800">
              <span className="flex items-center gap-1.5">
                <ListChecks className="w-3 h-3" /> Herramientas por solicitud
              </span>
              <span className="font-mono text-slate-300">
                {agentInfo?.limits?.max_tool_calls ?? '-'}
              </span>
            </li>
            <li className="flex items-center justify-between p-2 rounded-lg bg-slate-950 border border-slate-800">
              <span className="flex items-center gap-1.5">
                <Clock className="w-3 h-3" /> Traza persistida
              </span>
              <span className="font-mono text-slate-300">logs/agent_runs.jsonl</span>
            </li>
            <li className="flex items-center justify-between p-2 rounded-lg bg-slate-950 border border-slate-800">
              <span className="flex items-center gap-1.5">
                <BookOpen className="w-3 h-3" /> Documentos indexados
              </span>
              <span className="font-mono text-slate-300">
                {agentInfo?.knowledge_documents?.length ?? '-'}
              </span>
            </li>
          </ul>
        </div>
      </aside>
    </div>
  );
}

