import { useEffect, useMemo, useRef, useState } from "react";
import Chart from "chart.js/auto";
import { TreemapController, TreemapElement } from "chartjs-chart-treemap";
import { MatrixController, MatrixElement } from "chartjs-chart-matrix";

// treemap and heatmap are not part of Chart.js core.
Chart.register(TreemapController, TreemapElement, MatrixController, MatrixElement);

const DEFAULT_EMAIL = "Test.PBI@redingtongroup.com";
const CHAT_ENDPOINT =
  import.meta.env.VITE_CHAT_ENDPOINT || "http://127.0.0.1:8000/api/chatbot/chat";
const CHAT_STREAM_ENDPOINT =
  import.meta.env.VITE_CHAT_STREAM_ENDPOINT || `${CHAT_ENDPOINT}/stream`;
const AUTH_LOGIN_ENDPOINT =
  import.meta.env.VITE_AUTH_LOGIN_ENDPOINT || "http://127.0.0.1:8000/api/chatbot/auth/login";
const AUTH_REFRESH_ENDPOINT =
  import.meta.env.VITE_AUTH_REFRESH_ENDPOINT || "http://127.0.0.1:8000/api/chatbot/auth/refresh";
const AUTH_STORAGE_SLOT = "distribution_text2sql_token";
const AUTH_EMAIL_SLOT = "distribution_text2sql_email";

const HIDE_FORECAST_PANEL =
  import.meta.env.VITE_HIDE_FORECAST_PANEL === "true";
const FORECAST_SHOW_TOP_ONLY =
  import.meta.env.VITE_FORECAST_SHOW_TOP_ONLY === "true";

const STAGE_ORDER = ["sql", "table", "forecast", "answer", "chart", "followups"];
const stageIndex = (stage) => {
  const idx = STAGE_ORDER.indexOf(stage);
  return idx >= 0 ? idx + 1 : 0;
};

const SAMPLE_QUESTIONS = [
  "Show revenue by financial year for the last five years.",
  "Show year-over-year revenue growth by financial year.",
  "Show revenue wallet share by financial year for the last five years.",
  "Show revenue vs budget by financial year for the last five years.",
  "Show total vendor receivables by region for the current financial year.",
  "Show inventory value by SBU for the current financial year.",
  "Show partner backlog by country for the last five years.",
  "Show vendor backlog by country for the last five years.",
  "Show billed quantity by SBU for the current year.",
  "Show gross margin amount by SBU and month for the current year.",
  "Show net working capital by financial year for the last five years.",
  "give me revenue forecast for Apple in UAE"
];

const buildId = () => `msg-${Math.random().toString(36).slice(2, 9)}`;
const MAX_CHART_ROWS = 120;
const CHART_COLORS = [
  "#0f766e",
  "#38bdf8",
  "#f59e0b",
  "#22c55e",
  "#e11d48",
  "#14b8a6",
  "#94a3b8",
];

const isNumeric = (value) => Number.isFinite(Number(value));

const normalizeSeries = (series) => {
  if (!series) return "";
  if (Array.isArray(series)) return series[0] || "";
  return series;
};

const buildRevealSteps = () => STAGE_ORDER;

const parseInsightBlocks = (text) => {
  const lines = String(text || "").split(/\r?\n/);
  const blocks = [];
  let paragraphLines = [];
  let listItems = [];
  let orderedListItems = [];

  const flushParagraph = () => {
    if (!paragraphLines.length) return;
    blocks.push({ type: "paragraph", value: paragraphLines.join(" ") });
    paragraphLines = [];
  };

  const flushList = () => {
    if (listItems.length) {
      blocks.push({ type: "list", items: listItems });
      listItems = [];
    }
    if (orderedListItems.length) {
      blocks.push({ type: "ordered", items: orderedListItems });
      orderedListItems = [];
    }
  };

  const flushAll = () => {
    flushParagraph();
    flushList();
  };

  lines.forEach((line) => {
    const trimmed = line.trim();
    if (!trimmed) {
      flushAll();
      return;
    }

    const headerMatch = trimmed.match(/^#{1,6}\s+(.+?)\s*#*\s*$/);
    if (headerMatch) {
      flushAll();
      blocks.push({ type: "section", value: headerMatch[1] });
      return;
    }

    const boldSectionMatch = trimmed.match(/^\*\*([^*]+?)\*\*\s*:?\s*$/);
    if (boldSectionMatch) {
      flushAll();
      blocks.push({ type: "section", value: boldSectionMatch[1] });
      return;
    }

    const bulletMatch = trimmed.match(/^[*\-•]\s+(.+)$/);
    if (bulletMatch) {
      flushParagraph();
      if (orderedListItems.length) {
        blocks.push({ type: "ordered", items: orderedListItems });
        orderedListItems = [];
      }
      listItems.push(bulletMatch[1].trim());
      return;
    }

    const orderedMatch = trimmed.match(/^(\d+)[.)]\s+(.+)$/);
    if (orderedMatch) {
      flushParagraph();
      if (listItems.length) {
        blocks.push({ type: "list", items: listItems });
        listItems = [];
      }
      orderedListItems.push(orderedMatch[2].trim());
      return;
    }

    flushList();
    paragraphLines.push(trimmed);
  });

  flushAll();
  return blocks;
};

const INLINE_TOKEN_RE = /(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)/g;

// Sentiment markers emitted by the model: [[good up]]phrase[[/]] -> colour
// (good=green, bad=red) + arrow (up=▲, down=▼). Direction is OPTIONAL: [[good]]phrase[[/]]
// with no up/down renders colour only and no arrow, for a good/bad state that did not move.
//
// These are the ONLY source of colour. Sentiment is a business judgement -- a fall in
// cost is good, a rise in working capital is not -- so it can only be decided where the
// question, the rows and the metric's meaning are all still known, which is the model
// writing the answer. Nothing downstream sees more than words on a page, so nothing
// downstream re-derives it: unmarked text renders plain, which is the honest result when
// the model made no directional claim. See SENTIMENT_MARKER_RULES in app/prompts.py,
// shared by all four answer prompts.
const SENTIMENT_MARKER_RE = /\[\[(good|bad)(?:\s+(up|down))?\]\]([\s\S]*?)\[\[\/\]\]/g;

// An opening tag the model never closed (or a stray closer) will not match the pair
// regex, and would otherwise be shown to the user as literal "[[good up]]". Scrub only
// this exact marker vocabulary from text destined to render as-is, so a malformed
// response degrades to uncoloured prose instead of leaking markup.
const ORPHAN_MARKER_RE = /\[\[(?:good|bad)(?:\s+(?:up|down))?\]\]|\[\[\/\]\]/g;
const stripOrphanMarkers = (text) => text.replace(ORPHAN_MARKER_RE, "");

// Drop the markup but keep the wording, for regions that are never coloured: section
// headings and the Business Impact and Recommendations sections.
const stripAllMarkers = (text) =>
  String(text || "").replace(SENTIMENT_MARKER_RE, "$3").replace(ORPHAN_MARKER_RE, "");

// The Business Impact and Recommendations sections are interpretation and advice, not
// measured movements, so a green/red arrow there would claim a result that was never
// reported. This is a categorical region rule (like never colouring a section heading) - NOT
// a re-derivation of sentiment from the words: the model still decides good/bad and up/down
// for every movement it marks; this only guarantees these sections are always plain. The
// prompt also tells the model not to mark here; this guard is the guarantee for when it
// slips. See SENTIMENT_MARKER_RULES in app/prompts.py.
const UNCOLOURED_SECTION_RE =
  /^\s*(?:recommendation|recommended action|next step|action|business impact)/i;

const renderSentiment = (text, keyPrefix, suppress = false) => {
  const source = String(text || "");
  if (suppress) {
    return [<span key={`${keyPrefix}-t0`}>{stripAllMarkers(source)}</span>];
  }
  if (!source.includes("[[")) {
    return [<span key={`${keyPrefix}-t0`}>{source}</span>];
  }
  const nodes = [];
  let lastIndex = 0;
  let idx = 0;
  let match;
  SENTIMENT_MARKER_RE.lastIndex = 0;
  while ((match = SENTIMENT_MARKER_RE.exec(source))) {
    const [full, sentiment, direction, inner] = match;
    if (match.index > lastIndex) {
      nodes.push(
        <span key={`${keyPrefix}-t${idx++}`}>
          {stripOrphanMarkers(source.slice(lastIndex, match.index))}
        </span>
      );
    }
    const arrow = direction === "up" ? "▲" : direction === "down" ? "▼" : null;
    nodes.push(
      <span key={`${keyPrefix}-m${idx++}`} className={`delta delta-${sentiment}`}>
        {arrow ? (
          <span className="delta-arrow" aria-hidden="true">
            {arrow}
          </span>
        ) : null}
        {inner}
      </span>
    );
    lastIndex = match.index + full.length;
  }
  if (lastIndex < source.length) {
    nodes.push(
      <span key={`${keyPrefix}-t${idx++}`}>{stripOrphanMarkers(source.slice(lastIndex))}</span>
    );
  }
  return nodes;
};

const renderInlineMarkdown = (text, keyPrefix, suppress = false) => {
  const parts = String(text || "").split(INLINE_TOKEN_RE).filter(Boolean);
  return parts.map((part, idx) => {
    const boldMatch = part.match(/^\*\*([^*]+)\*\*$/);
    if (boldMatch) {
      return (
        <strong key={`${keyPrefix}-b-${idx}`}>
          {renderSentiment(boldMatch[1], `${keyPrefix}-b-${idx}`, suppress)}
        </strong>
      );
    }
    const italicMatch = part.match(/^\*([^*\s][^*]*)\*$/);
    if (italicMatch) {
      return (
        <em key={`${keyPrefix}-i-${idx}`}>
          {renderSentiment(italicMatch[1], `${keyPrefix}-i-${idx}`, suppress)}
        </em>
      );
    }
    const codeMatch = part.match(/^`([^`]+)`$/);
    if (codeMatch) {
      return (
        <code key={`${keyPrefix}-c-${idx}`} className="insight-code">
          {codeMatch[1]}
        </code>
      );
    }
    return (
      <span key={`${keyPrefix}-t-${idx}`}>
        {renderSentiment(part, `${keyPrefix}-t-${idx}`, suppress)}
      </span>
    );
  });
};

function InsightsContent({ text }) {
  const blocks = parseInsightBlocks(text);
  if (!blocks.length) return <div className="message-body">{text}</div>;

  // The model is the authority on colour/arrow for every movement it marks. Some regions are
  // categorically never coloured: section headings, and the Business Impact and
  // Recommendations sections (interpretation and advice, not measured results). A heading
  // applies to every block after it until the next heading, so walk once and flag which
  // blocks fall inside an uncoloured section.
  let inUncoloured = false;
  const suppressed = blocks.map((block) => {
    if (block.type === "section") {
      inUncoloured = UNCOLOURED_SECTION_RE.test(String(block.value || "").replace(/[*_#]/g, ""));
    }
    return inUncoloured;
  });

  return (
    <div className="insights-rich">
      {blocks.map((block, idx) => {
        if (block.type === "list") {
          return (
            <ul key={`insight-list-${idx}`} className="insight-list">
              {block.items.map((item, itemIdx) => (
                <li key={`insight-item-${idx}-${itemIdx}`} className="insight-item">
                  {renderInlineMarkdown(item, `insight-item-${idx}-${itemIdx}`, suppressed[idx])}
                </li>
              ))}
            </ul>
          );
        }
        if (block.type === "ordered") {
          return (
            <ol key={`insight-olist-${idx}`} className="insight-list insight-list-ordered">
              {block.items.map((item, itemIdx) => (
                <li key={`insight-oitem-${idx}-${itemIdx}`} className="insight-item">
                  {renderInlineMarkdown(item, `insight-oitem-${idx}-${itemIdx}`, suppressed[idx])}
                </li>
              ))}
            </ol>
          );
        }
        if (block.type === "section") {
          return (
            <p key={`insight-section-${idx}`} className="insight-section-title">
              {renderInlineMarkdown(block.value, `insight-section-${idx}`, true)}
            </p>
          );
        }
        return (
          <p key={`insight-para-${idx}`} className="insight-paragraph">
            {renderInlineMarkdown(block.value, `insight-para-${idx}`, suppressed[idx])}
          </p>
        );
      })}
    </div>
  );
}

const inferKeys = (rows, chart) => {
  if (!rows || !rows.length) {
    return { xKey: "", yKey: "", seriesKey: "" };
  }
  const columns = Object.keys(rows[0]);
  const numericColumns = columns.filter((col) =>
    rows.some((row) => isNumeric(row[col]))
  );
  const categoricalColumns = columns.filter((col) => !numericColumns.includes(col));
  const xCandidate = chart?.x;
  const xKey =
    (xCandidate && columns.includes(xCandidate) && xCandidate) ||
    categoricalColumns[0] ||
    columns[0] ||
    "";
  const yCandidate = chart?.y;
  const yKey =
    (yCandidate && columns.includes(yCandidate) && yCandidate) ||
    numericColumns.find((col) => col !== xKey) ||
    numericColumns[0] ||
    "";
  const seriesCandidate = normalizeSeries(chart?.series);
  const seriesKey =
    seriesCandidate && columns.includes(seriesCandidate) ? seriesCandidate : "";
  return { xKey, yKey, seriesKey };
};

const buildDataset = (rows, xKey, yKey, seriesKey) => {
  const cappedRows = rows.slice(0, MAX_CHART_ROWS);
  const labelSet = new Map();
  const dataMap = new Map();
  const seriesValues = new Set();

  cappedRows.forEach((row) => {
    const label = row[xKey];
    if (!labelSet.has(label)) {
      labelSet.set(label, label);
    }
    const yVal = Number(row[yKey]);
    if (!Number.isFinite(yVal)) return;
    if (seriesKey) {
      const seriesVal = row[seriesKey];
      if (seriesVal !== undefined && seriesVal !== null) {
        seriesValues.add(seriesVal);
        const key = `${seriesVal}||${label}`;
        dataMap.set(key, (dataMap.get(key) || 0) + yVal);
      }
    } else {
      dataMap.set(label, (dataMap.get(label) || 0) + yVal);
    }
  });

  const labels = Array.from(labelSet.keys());
  const numericLabels = labels.every((label) => isNumeric(label));
  if (numericLabels) {
    labels.sort((a, b) => Number(a) - Number(b));
  }

  if (!seriesKey) {
    return {
      labels,
      datasets: [
        {
          label: yKey,
          data: labels.map((label) => dataMap.get(label) ?? null),
        },
      ],
    };
  }

  const seriesList = Array.from(seriesValues).slice(0, 6);
  return {
    labels,
    datasets: seriesList.map((seriesVal, index) => ({
      label: String(seriesVal),
      data: labels.map(
        (label) => dataMap.get(`${seriesVal}||${label}`) ?? null
      ),
      borderColor: CHART_COLORS[index % CHART_COLORS.length],
      backgroundColor: `${CHART_COLORS[index % CHART_COLORS.length]}55`,
    })),
  };
};

// Aggregates one dataset per measure column (for multi-measure charts where the
// "series" are the measures themselves, not a categorical column).
const buildMultiMeasureDataset = (rows, xKey, measures) => {
  const cappedRows = rows.slice(0, MAX_CHART_ROWS);
  const labelSet = new Map();
  cappedRows.forEach((row) => {
    if (!labelSet.has(row[xKey])) labelSet.set(row[xKey], row[xKey]);
  });
  const labels = Array.from(labelSet.keys());
  if (labels.every((label) => isNumeric(label))) {
    labels.sort((a, b) => Number(a) - Number(b));
  }
  const datasets = measures.map((measure, index) => {
    const totals = new Map();
    cappedRows.forEach((row) => {
      const value = Number(row[measure]);
      if (!Number.isFinite(value)) return;
      totals.set(row[xKey], (totals.get(row[xKey]) || 0) + value);
    });
    return {
      label: measure,
      data: labels.map((label) => totals.get(label) ?? null),
      borderColor: CHART_COLORS[index % CHART_COLORS.length],
      backgroundColor: `${CHART_COLORS[index % CHART_COLORS.length]}88`,
    };
  });
  return { labels, datasets };
};

// Maps a preset chart_type from the backend to a Chart.js-native type plus the
// rendering flags ChartCard needs (indexAxis, stacked, fill, multi-series).
const CHART_TYPE_TO_JS = {
  bar: { type: "bar" },
  hbar: { type: "bar", indexAxis: "y" },
  line: { type: "line" },
  area: { type: "line", fill: true },
  pie: { type: "pie" },
  donut: { type: "doughnut" },
  grouped_bar: { type: "bar", multi: true },
  stacked_bar: { type: "bar", multi: true, stacked: true },
  multi_line: { type: "line", multi: true },
  scatter: { type: "scatter", builder: "scatter", scales: "linear" },
  waterfall: { type: "bar", builder: "waterfall" },
  funnel: { type: "bar", builder: "funnel", indexAxis: "y" },
  treemap: { type: "treemap", builder: "treemap", scales: "none" },
  heatmap: { type: "matrix", builder: "heatmap", scales: "category" },
  table: { type: "table" },
};

// Chart types whose slices are coloured individually rather than per dataset.
const SLICE_COLOURED = new Set(["pie", "doughnut"]);

const numOf = (v) => (Number.isFinite(Number(v)) ? Number(v) : 0);

// --- custom data builders for the non-core chart types -----------------------

// Cumulative bridge: each bar floats from the running total to the new total, so
// you can see what each category contributed. Final bar is the resulting total.
const buildWaterfallData = (rows, xKey, yKey) => {
  let running = 0;
  const bars = [];
  const colours = [];
  const labels = [];
  rows.forEach((row) => {
    const v = numOf(row[yKey]);
    bars.push([running, running + v]);
    colours.push(v >= 0 ? "#22c55e" : "#ef4444");
    labels.push(String(row[xKey] ?? ""));
    running += v;
  });
  labels.push("Total");
  bars.push([0, running]);
  colours.push("#38bdf8");
  return {
    labels,
    datasets: [{ label: yKey, data: bars, backgroundColor: colours, borderWidth: 0 }],
  };
};

// Descending centred bars, widest at the top.
const buildFunnelData = (rows, xKey, yKey) => {
  const sorted = [...rows].sort((a, b) => numOf(b[yKey]) - numOf(a[yKey]));
  return {
    labels: sorted.map((r) => String(r[xKey] ?? "")),
    datasets: [
      {
        label: yKey,
        data: sorted.map((r) => {
          const v = numOf(r[yKey]);
          return [-v / 2, v / 2];
        }),
        backgroundColor: sorted.map(
          (_, i) => CHART_COLORS[i % CHART_COLORS.length]
        ),
        borderWidth: 0,
      },
    ],
  };
};

// x and y are both measures here, so each row becomes one point.
const buildScatterData = (rows, xKey, yKey, labelKey) => ({
  labels: [],
  datasets: [
    {
      label: `${yKey} vs ${xKey}`,
      data: rows.map((r) => ({
        x: numOf(r[xKey]),
        y: numOf(r[yKey]),
        _label: labelKey ? String(r[labelKey] ?? "") : "",
      })),
      backgroundColor: CHART_COLORS[0],
      pointRadius: 5,
      pointHoverRadius: 7,
      showLine: false,
    },
  ],
});

const buildTreemapData = (rows, xKey, yKey) => ({
  labels: [],
  datasets: [
    {
      label: yKey,
      tree: rows
        .map((r) => ({ _label: String(r[xKey] ?? ""), _value: Math.abs(numOf(r[yKey])) }))
        .filter((d) => d._value > 0),
      key: "_value",
      groups: ["_label"],
      borderWidth: 1,
      borderColor: "rgba(11,17,32,0.85)",
      backgroundColor: (ctx) =>
        ctx.type === "data"
          ? CHART_COLORS[ctx.dataIndex % CHART_COLORS.length]
          : "transparent",
      labels: {
        display: true,
        color: "#f8fafc",
        font: { size: 11 },
        formatter: (ctx) => ctx.raw?._data?._label ?? "",
      },
    },
  ],
});

// Two categorical axes with colour as the measure.
const buildHeatmapData = (rows, xKey, yKey, seriesKey) => {
  const xs = [...new Set(rows.map((r) => String(r[xKey] ?? "")))];
  const ys = [...new Set(rows.map((r) => String(r[seriesKey] ?? "")))];
  const values = rows.map((r) => numOf(r[yKey]));
  const min = Math.min(...values, 0);
  const max = Math.max(...values, 0);
  const span = max - min || 1;
  return {
    labels: [],
    _xs: xs,
    _ys: ys,
    datasets: [
      {
        label: yKey,
        data: rows.map((r) => ({
          x: String(r[xKey] ?? ""),
          y: String(r[seriesKey] ?? ""),
          v: numOf(r[yKey]),
        })),
        backgroundColor: (ctx) => {
          const v = ctx.raw?.v;
          if (!Number.isFinite(v)) return "rgba(148,163,184,0.15)";
          const t = (v - min) / span;
          return `rgba(56, 189, 248, ${(0.15 + t * 0.8).toFixed(3)})`;
        },
        borderWidth: 1,
        borderColor: "rgba(11,17,32,0.6)",
        width: (ctx) => (ctx.chart.chartArea?.width || 0) / Math.max(xs.length, 1) - 2,
        height: (ctx) => (ctx.chart.chartArea?.height || 0) / Math.max(ys.length, 1) - 2,
      },
    ],
  };
};

// Builds a single Chart.js config for the selected chart_type, using the
// x / y / series / measures the backend inferred in chart_options.
const buildOptionConfig = (rows, chartOptions, chartType) => {
  const mapping = CHART_TYPE_TO_JS[chartType] || CHART_TYPE_TO_JS.bar;
  const columns = rows && rows.length ? Object.keys(rows[0]) : [];
  const fallback = inferKeys(rows, null);
  // Each option may carry its own axes (the LLM selector picks different views of
  // the same rows). Fall back to the shared top-level values for preset options.
  const picked = Array.isArray(chartOptions?.options)
    ? chartOptions.options.find((o) => o.chart_type === chartType)
    : null;
  const pick = (key) => {
    const own = picked?.[key];
    if (own && columns.includes(own)) return own;
    const shared = chartOptions?.[key];
    if (shared && columns.includes(shared)) return shared;
    return null;
  };
  const xKey = pick("x") || fallback.xKey;
  const yKey = pick("y") || fallback.yKey;
  const seriesKey = pick("series") || "";
  const measures = Array.isArray(chartOptions?.measures)
    ? chartOptions.measures.filter((col) => columns.includes(col))
    : [];

  let data;
  if (mapping.builder) {
    if (mapping.builder === "waterfall") data = buildWaterfallData(rows, xKey, yKey);
    else if (mapping.builder === "funnel") data = buildFunnelData(rows, xKey, yKey);
    else if (mapping.builder === "scatter") data = buildScatterData(rows, xKey, yKey, seriesKey);
    else if (mapping.builder === "treemap") data = buildTreemapData(rows, xKey, yKey);
    else if (mapping.builder === "heatmap") data = buildHeatmapData(rows, xKey, yKey, seriesKey);
    return {
      key: chartType,
      type: mapping.type,
      indexAxis: mapping.indexAxis || "x",
      stacked: false,
      scalesMode: mapping.scales || "default",
      title: picked?.title || chartOptions?.title || `${yKey} by ${xKey}`,
      data,
      xKey,
      yKey,
    };
  }
  if (mapping.multi) {
    if (seriesKey) {
      data = buildDataset(rows, xKey, yKey, seriesKey);
    } else if (measures.length >= 2) {
      data = buildMultiMeasureDataset(rows, xKey, measures);
    } else {
      data = buildDataset(rows, xKey, yKey, "");
    }
  } else {
    // Single-series chart types aggregate by x and ignore any series column.
    data = buildDataset(rows, xKey, yKey, "");
  }

  if (mapping.fill) {
    data = {
      ...data,
      datasets: data.datasets.map((dataset) => ({ ...dataset, fill: true })),
    };
  }

  return {
    key: chartType,
    type: mapping.type,
    indexAxis: mapping.indexAxis || "x",
    stacked: Boolean(mapping.stacked),
    title: picked?.title || chartOptions?.title || `${yKey} by ${xKey}`,
    data,
    xKey,
    yKey,
  };
};

const buildHistoricalSeriesForForecast = (rows, useMonthly = false) => {
  if (!Array.isArray(rows) || !rows.length) {
    return { labels: [], values: [] };
  }
  const first = rows[0] || {};
  if (!Object.prototype.hasOwnProperty.call(first, "FINANCIALYEAR")) {
    return { labels: [], values: [] };
  }

  const metricCandidates = [
    "TARGET_VALUE",
    "REVENUE",
    "NETSALES_FP",
    "VALUE",
    "AMOUNT",
  ];
  const metricKey = metricCandidates.find((key) =>
    Object.prototype.hasOwnProperty.call(first, key)
  );
  const fallbackMetricKey =
    metricKey ||
    Object.keys(first).find((key) => {
      const normalized = String(key).toUpperCase();
      if (
        normalized.includes("YEAR") ||
        normalized.includes("MONTH") ||
        normalized.includes("RANK") ||
        normalized.includes("EMAIL")
      ) {
        return false;
      }
      return rows.some((row) => Number.isFinite(Number(row[key])));
    });

  if (!fallbackMetricKey) {
    return { labels: [], values: [] };
  }

  if (useMonthly && Object.prototype.hasOwnProperty.call(first, "FY_MONTHNO")) {
    const totalsByPeriod = new Map();
    rows.forEach((row) => {
      const year = Number(row.FINANCIALYEAR);
      const month = Number(row.FY_MONTHNO);
      if (!Number.isFinite(year) || !Number.isFinite(month)) return;
      const value = Number(row[fallbackMetricKey]);
      if (!Number.isFinite(value)) return;
      const key = `${year}-${month}`;
      totalsByPeriod.set(key, (totalsByPeriod.get(key) || 0) + value);
    });

    const orderedKeys = Array.from(totalsByPeriod.keys()).sort((a, b) => {
      const [yearA, monthA] = a.split("-").map((v) => Number(v));
      const [yearB, monthB] = b.split("-").map((v) => Number(v));
      if (yearA !== yearB) return yearA - yearB;
      return monthA - monthB;
    });

    return {
      labels: orderedKeys.map((key) => {
        const [year, month] = key.split("-");
        return `FY${year}-M${String(month).padStart(2, "0")}`;
      }),
      values: orderedKeys.map((key) => totalsByPeriod.get(key) ?? null),
    };
  }

  const totalsByYear = new Map();
  rows.forEach((row) => {
    const year = Number(row.FINANCIALYEAR);
    if (!Number.isFinite(year)) return;
    const value = Number(row[fallbackMetricKey]);
    if (!Number.isFinite(value)) return;
    totalsByYear.set(year, (totalsByYear.get(year) || 0) + value);
  });

  const years = Array.from(totalsByYear.keys()).sort((a, b) => a - b);
  return {
    labels: years.map((year) => `FY${year}`),
    values: years.map((year) => totalsByYear.get(year) ?? null),
  };
};

const extractChartDataBounds = (datasets) => {
  let minVal = Infinity;
  let maxVal = -Infinity;
  datasets.forEach((dataset) => {
    if (Array.isArray(dataset.data)) {
      dataset.data.forEach((value) => {
        if (Number.isFinite(value)) {
          if (value < minVal) minVal = value;
          if (value > maxVal) maxVal = value;
        }
      });
    }
  });
  return minVal === Infinity
    ? { min: 0, max: 1 }
    : { min: minVal, max: maxVal };
};

const buildForecastChartConfigs = (forecast, rows) => {
  const monthlyPoints = Array.isArray(forecast?.monthly_forecast_points)
    ? forecast.monthly_forecast_points
    : [];
  const points = monthlyPoints.length
    ? monthlyPoints
    : Array.isArray(forecast?.forecast_points)
      ? forecast.forecast_points
      : [];
  if (!points.length) return [];

  const historical = buildHistoricalSeriesForForecast(rows, monthlyPoints.length > 0);
  const hasHistorical = historical.labels.length > 0;

  const comparisonSource = monthlyPoints.length
    ? forecast?.comparison_monthly_points
    : forecast?.comparison_forecast_points;
  const comparisonMap =
    comparisonSource && typeof comparisonSource === "object" ? comparisonSource : {};
  const backtestMap =
    forecast?.comparison_backtest && typeof forecast.comparison_backtest === "object"
      ? forecast.comparison_backtest
      : {};
  const modelOrder = [
    { key: "exponential_smoothing", label: "SES", color: CHART_COLORS[0], id: "ses" },
    { key: "arima", label: "ARIMA", color: CHART_COLORS[4], id: "arima" },
    { key: "sarimax", label: "SARIMAX", color: CHART_COLORS[1], id: "sarimax" },
    { key: "xgboost", label: "XGBoost", color: CHART_COLORS[3], id: "xgboost" },
    { key: "auto_arima", label: "AutoARIMA", color: CHART_COLORS[5], id: "auto-arima" },
    { key: "auto_ets", label: "AutoETS", color: CHART_COLORS[6], id: "auto-ets" },
    { key: "auto_theta", label: "AutoTheta", color: CHART_COLORS[2], id: "auto-theta" },
  ];
  const modelSeries = modelOrder
    .map((model) => {
      const pointsForModel = Array.isArray(comparisonMap[model.key]) ? comparisonMap[model.key] : [];
      const backtestForModel = Array.isArray(backtestMap[model.key]) ? backtestMap[model.key] : [];
      return { ...model, points: pointsForModel, backtest: backtestForModel };
    })
    .filter((model) => model.points.length > 0);
  const hasComparison = modelSeries.length >= 2;

  const historicalValueByLabel = new Map(
    historical.labels.map((label, idx) => [label, historical.values[idx]])
  );
  const trainingEndLabel = monthlyPoints.length > 0
    ? `FY${forecast?.training_end_fy}-M12`
    : `FY${forecast?.training_end_fy}`;
  const lastHistoricalLabel = hasHistorical
    ? historical.labels[historical.labels.length - 1]
    : "";
  const lastHistoricalValue = hasHistorical
    ? Number(historical.values[historical.values.length - 1])
    : null;
  const buildModelChart = (chartKey, chartTitle, modelLabel, modelPoints, backtestPoints) => {
    const forecastLabels = modelPoints.map((pt) => pt.period);
    const labels = Array.from(new Set([...historical.labels, ...forecastLabels]));
    const pointByPeriod = new Map(modelPoints.map((pt) => [pt.period, pt]));
    const backtestPredByPeriod = new Map(
      backtestPoints.map((pt) => [String(pt.period), Number(pt.predicted)])
    );
    const truthByPeriod = new Map(
      backtestPoints.map((pt) => [String(pt.period), Number(pt.actual)])
    );
    const firstForecastPoint = modelPoints.length > 0 ? modelPoints[0] : null;
    const bridgeStartLabel = labels.includes(trainingEndLabel)
      ? trainingEndLabel
      : lastHistoricalLabel;
    const bridgeStartValueRaw = historicalValueByLabel.get(bridgeStartLabel);
    const bridgeStartValue = Number.isFinite(Number(bridgeStartValueRaw))
      ? Number(bridgeStartValueRaw)
      : lastHistoricalValue;
    const bridgeEndLabel = firstForecastPoint?.period || "";
    const bridgeMidEndValue = Number.isFinite(Number(firstForecastPoint?.value))
      ? Number(firstForecastPoint.value)
      : null;
    const bridgeLowerEndValue = Number.isFinite(Number(firstForecastPoint?.lower_bound))
      ? Number(firstForecastPoint.lower_bound)
      : null;
    const bridgeUpperEndValue = Number.isFinite(Number(firstForecastPoint?.upper_bound))
      ? Number(firstForecastPoint.upper_bound)
      : null;

    return {
      key: chartKey,
      type: "line",
      title: chartTitle,
      xKey: "Period",
      yKey: "Forecast",
      data: {
        labels,
        datasets: [
          ...(hasHistorical
            ? [
                {
                  label: "Actual",
                  yAxisID: "y",
                  data: labels.map((label) => historicalValueByLabel.get(label) ?? null),
                  borderColor: CHART_COLORS[1],
                  backgroundColor: `${CHART_COLORS[1]}33`,
                },
              ]
            : []),
          {
            label: `${modelLabel} Forecast`,
            yAxisID: "y",
            data: labels.map((label) => {
              const point = pointByPeriod.get(label);
              return point ? Number(point.value) : null;
            }),
            borderColor: CHART_COLORS[3],
            backgroundColor: `${CHART_COLORS[3]}33`,
            borderDash: hasHistorical ? [8, 4] : undefined,
          },
          ...(bridgeStartLabel && bridgeEndLabel && Number.isFinite(bridgeStartValue) && Number.isFinite(bridgeMidEndValue)
            ? [
                {
                  label: `${modelLabel} Forecast Bridge`,
                  isBridge: true,
                  yAxisID: "y",
                  data: labels.map((label) => {
                    if (label === bridgeStartLabel) return Number(bridgeStartValue);
                    if (label === bridgeEndLabel) return Number(bridgeMidEndValue);
                    return null;
                  }),
                  borderColor: CHART_COLORS[3],
                  backgroundColor: `${CHART_COLORS[3]}00`,
                  borderDash: [4, 4],
                  pointRadius: 0,
                  pointHoverRadius: 0,
                  borderWidth: 2,
                },
              ]
            : []),
          {
            label: "Tail Actual (Backtest)",
            yAxisID: "y",
            data: labels.map((label) => (truthByPeriod.has(label) ? truthByPeriod.get(label) : null)),
            borderColor: CHART_COLORS[0],
            backgroundColor: `${CHART_COLORS[0]}66`,
            tension: 0,
            pointRadius: 4,
            pointHoverRadius: 5,
            borderWidth: 0,
            showLine: false,
          },
          {
            label: `${modelLabel} Backtest Pred (Historical)`,
            yAxisID: "y",
            data: labels.map((label) =>
              backtestPredByPeriod.has(label) ? backtestPredByPeriod.get(label) : null
            ),
            borderColor: CHART_COLORS[3],
            backgroundColor: `${CHART_COLORS[3]}88`,
            tension: 0,
            pointRadius: 3,
            pointHoverRadius: 4,
            borderWidth: 1,
            borderDash: [2, 2],
            showLine: true,
          },
          {
            label: "Lower",
            yAxisID: "y",
            data: labels.map((label) => {
              const point = pointByPeriod.get(label);
              return point ? Number(point.lower_bound) : null;
            }),
            borderColor: CHART_COLORS[6],
            backgroundColor: `${CHART_COLORS[6]}22`,
            borderDash: [6, 4],
            pointRadius: 0,
          },
          ...(bridgeStartLabel && bridgeEndLabel && Number.isFinite(bridgeStartValue) && Number.isFinite(bridgeLowerEndValue)
            ? [
                {
                  label: "Lower Bridge",
                  isBridge: true,
                  yAxisID: "y",
                  data: labels.map((label) => {
                    if (label === bridgeStartLabel) return Number(bridgeStartValue);
                    if (label === bridgeEndLabel) return Number(bridgeLowerEndValue);
                    return null;
                  }),
                  borderColor: CHART_COLORS[6],
                  backgroundColor: `${CHART_COLORS[6]}00`,
                  borderDash: [4, 4],
                  pointRadius: 0,
                  pointHoverRadius: 0,
                  borderWidth: 2,
                },
              ]
            : []),
          {
            label: "Upper",
            yAxisID: "y",
            data: labels.map((label) => {
              const point = pointByPeriod.get(label);
              return point ? Number(point.upper_bound) : null;
            }),
            borderColor: CHART_COLORS[2],
            backgroundColor: `${CHART_COLORS[2]}22`,
            borderDash: [6, 4],
            pointRadius: 0,
          },
          ...(bridgeStartLabel && bridgeEndLabel && Number.isFinite(bridgeStartValue) && Number.isFinite(bridgeUpperEndValue)
            ? [
                {
                  label: "Upper Bridge",
                  isBridge: true,
                  yAxisID: "y",
                  data: labels.map((label) => {
                    if (label === bridgeStartLabel) return Number(bridgeStartValue);
                    if (label === bridgeEndLabel) return Number(bridgeUpperEndValue);
                    return null;
                  }),
                  borderColor: CHART_COLORS[2],
                  backgroundColor: `${CHART_COLORS[2]}00`,
                  borderDash: [4, 4],
                  pointRadius: 0,
                  pointHoverRadius: 0,
                  borderWidth: 2,
                },
              ]
            : []),
        ],
      },
    };
  };

  const baseConfigs = hasComparison
    ? modelSeries.map((model) =>
        buildModelChart(
          `forecast-${model.id}`,
          monthlyPoints.length > 0
            ? `${model.label} Forecast + Tail Backtest (Monthly)`
            : `${model.label} Forecast + Tail Backtest`,
          model.label,
          model.points,
          model.backtest
        )
      )
    : [
        buildModelChart(
          "forecast-main",
          hasHistorical
            ? monthlyPoints.length > 0
              ? "Historical + Forecast by Month"
              : "Historical + Forecast by Period"
            : monthlyPoints.length > 0
              ? "Forecast by Month"
              : "Forecast by Period",
          "Forecast",
          points,
          []
        ),
      ];

  const breakdown = Array.isArray(forecast?.breakdown) ? forecast.breakdown : [];
  if (!breakdown.length) return baseConfigs;

  const forecastLabels = points.map((pt) => pt.period);

  const valueTotals = new Map();
  breakdown.forEach((row) => {
    const key = String(row.value ?? "").trim();
    const val = Number(row.forecast);
    if (!key || !Number.isFinite(val)) return;
    valueTotals.set(key, (valueTotals.get(key) || 0) + val);
  });

  const topValues = Array.from(valueTotals.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6)
    .map(([value]) => value);
  if (!topValues.length) return baseConfigs;

  const byValuePeriod = new Map();
  breakdown.forEach((row) => {
    const value = String(row.value ?? "").trim();
    const period = String(row.period ?? "").trim();
    const amount = Number(row.forecast);
    if (!topValues.includes(value) || !period || !Number.isFinite(amount)) return;
    byValuePeriod.set(`${value}||${period}`, amount);
  });

  const breakdownLabels = forecastLabels;
  baseConfigs.push({
    key: "forecast-breakdown",
    type: "bar",
    title: `Breakdown Forecast (${String(forecast.breakdown[0]?.dimension || "Dimension")})`,
    xKey: "Period",
    yKey: "Forecast",
    data: {
      labels: breakdownLabels,
      datasets: topValues.map((value, idx) => ({
        label: value,
        data: breakdownLabels.map((period) => byValuePeriod.get(`${value}||${period}`) ?? null),
        borderColor: CHART_COLORS[idx % CHART_COLORS.length],
        backgroundColor: `${CHART_COLORS[idx % CHART_COLORS.length]}88`,
      })),
    },
  });

  return baseConfigs;
};

// Pie/doughnut and treemap have no axes; scatter needs a numeric x; the heatmap
// needs two categorical axes driven by the values the builder collected.
function buildScales(config, chartText, chartGrid) {
  const mode = config.scalesMode || "default";
  if (SLICE_COLOURED.has(config.type) || mode === "none") return {};
  const tick = { color: chartText };
  const grid = { color: chartGrid };
  if (mode === "category") {
    return {
      x: { type: "category", labels: config.data?._xs || [], offset: true, ticks: tick, grid: { display: false } },
      y: { type: "category", labels: config.data?._ys || [], offset: true, ticks: tick, grid: { display: false } },
    };
  }
  if (mode === "linear") {
    return {
      x: { type: "linear", title: { display: true, text: config.xKey, color: chartText }, ticks: tick, grid },
      y: { type: "linear", title: { display: true, text: config.yKey, color: chartText }, ticks: tick, grid },
    };
  }
  return {
    x: { stacked: Boolean(config.stacked), ticks: tick, grid },
    y: {
      stacked: Boolean(config.stacked),
      ticks: tick,
      grid,
      ...(config.yAxisBounds && { min: config.yAxisBounds.min, max: config.yAxisBounds.max }),
    },
  };
}

function ChartCard({ config, hideTitle = false }) {
  const canvasRef = useRef(null);
  const chartRef = useRef(null);

  useEffect(() => {
    if (!config) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (chartRef.current) {
      chartRef.current.destroy();
    }

    const rootStyles = getComputedStyle(document.documentElement);
    const chartText = rootStyles.getPropertyValue("--chart-text").trim() || "#cbd5f5";
    const chartGrid =
      rootStyles.getPropertyValue("--chart-grid").trim() ||
      "rgba(148, 163, 184, 0.2)";
    const tooltipBg =
      rootStyles.getPropertyValue("--chart-tooltip").trim() || "#0b1120";

    const baseDataset = config.data.datasets.map((dataset, index) => ({
      ...dataset,
      borderColor:
        dataset.borderColor || CHART_COLORS[index % CHART_COLORS.length],
      backgroundColor:
        dataset.backgroundColor || `${CHART_COLORS[index % CHART_COLORS.length]}66`,
      tension: 0.35,
      borderWidth: dataset.borderWidth ?? 2,
      // Scatter supplies its own radius; overriding it to 0 would hide the points.
      pointRadius:
        dataset.pointRadius ?? (config.type === "line" ? 3 : 0),
    }));

    if (SLICE_COLOURED.has(config.type) && baseDataset[0]) {
      baseDataset[0] = {
        ...baseDataset[0],
        backgroundColor: config.data.labels.map(
          (_, idx) => CHART_COLORS[idx % CHART_COLORS.length]
        ),
        borderColor: "#0b1120",
        borderWidth: 1,
      };
    }

    const chartConfig = {
      type: config.type,
      data: {
        labels: config.data.labels,
        datasets: baseDataset,
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        color: chartText,
        indexAxis: config.indexAxis || "x",
        interaction: { mode: "nearest", intersect: false },
        plugins: {
          legend: {
            display:
              SLICE_COLOURED.has(config.type) ||
              (baseDataset.length > 1 &&
                !["treemap", "matrix"].includes(config.type)),
            position: "bottom",
            labels: {
              color: chartText,
              filter: (item, chartData) => {
                const ds = chartData?.datasets?.[item.datasetIndex];
                return !ds?.isBridge;
              },
            },
          },
          tooltip: {
            backgroundColor: tooltipBg,
            titleColor: chartText,
            bodyColor: chartText,
            filter: (ctx) => !ctx?.dataset?.isBridge,
            callbacks: {
              label: (ctx) => {
                const fmt = (v) =>
                  Number.isFinite(Number(v)) ? Number(v).toLocaleString() : v;
                if (config.type === "matrix") {
                  const r = ctx.raw || {};
                  return `${r.y} / ${r.x}: ${fmt(r.v)}`;
                }
                if (config.type === "treemap") {
                  const d = ctx.raw?._data || {};
                  return `${d._label ?? ""}: ${fmt(d._value)}`;
                }
                if (config.type === "scatter") {
                  const r = ctx.raw || {};
                  const name = r._label ? `${r._label} — ` : "";
                  return `${name}${config.xKey}: ${fmt(r.x)}, ${config.yKey}: ${fmt(r.y)}`;
                }
                if (Array.isArray(ctx.raw)) {
                  // Floating bars (waterfall / funnel): report the span, not the pair.
                  return `${ctx.dataset.label || config.yKey}: ${fmt(
                    Number(ctx.raw[1]) - Number(ctx.raw[0])
                  )}`;
                }
                const value =
                  ctx.parsed?.y ?? ctx.parsed ?? ctx.raw ?? ctx.formattedValue;
                return `${ctx.dataset.label || config.yKey}: ${fmt(value)}`;
              },
            },
          },
        },
        scales: buildScales(config, chartText, chartGrid),
      },
    };

    chartRef.current = new Chart(canvas, chartConfig);
    return () => {
      if (chartRef.current) {
        chartRef.current.destroy();
      }
    };
  }, [config]);

  if (!config) return null;

  return (
    <div className="chart-card">
      {!hideTitle ? <div className="chart-title">{config.title}</div> : null}
      <div className="chart-canvas">
        <canvas ref={canvasRef} />
      </div>
    </div>
  );
}

// Renders the result table for the "table" chart option, limited to the
// dimensions + measures the backend picked for this shape.
function ChartDataTable({ rows, chartOptions }) {
  const columns = useMemo(() => {
    const dims = Array.isArray(chartOptions?.dimensions) ? chartOptions.dimensions : [];
    const measures = Array.isArray(chartOptions?.measures) ? chartOptions.measures : [];
    const picked = [...dims, ...measures];
    if (picked.length) return picked;
    return rows && rows.length ? Object.keys(rows[0]) : [];
  }, [rows, chartOptions]);

  if (!rows || !rows.length) return null;

  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            {columns.map((col) => (
              <th key={col}>{col}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.slice(0, 50).map((row, idx) => (
            <tr key={idx}>
              {columns.map((col) => (
                <td key={col}>{formatResultValue(row[col])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// Chart panel driven by the backend's preset chart_options: renders toggle
// pills for each allowed chart type and re-renders the chart client-side.
function ChartOptionsPanel({ chartOptions, rows }) {
  const options = Array.isArray(chartOptions?.options) ? chartOptions.options : [];
  const [active, setActive] = useState(null);
  useEffect(() => {
    setActive(chartOptions?.default || options[0]?.chart_type || null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [chartOptions]);

  const activeType = active || chartOptions?.default || options[0]?.chart_type || null;
  const config = useMemo(
    () =>
      activeType && activeType !== "table"
        ? buildOptionConfig(rows, chartOptions, activeType)
        : null,
    [rows, chartOptions, activeType]
  );

  if (!rows || rows.length <= 1 || !options.length) return null;

  return (
    <div className="chart-options-panel">
      <div className="chart-toggle" role="tablist">
        {options.map((opt) => (
          <button
            key={opt.chart_type}
            type="button"
            role="tab"
            aria-selected={opt.chart_type === activeType}
            className={`chart-toggle-pill${
              opt.chart_type === activeType ? " active" : ""
            }`}
            onClick={() => setActive(opt.chart_type)}
          >
            {opt.label}
          </button>
        ))}
      </div>
      {activeType === "table" ? (
        <ChartDataTable rows={rows} chartOptions={chartOptions} />
      ) : config ? (
        <ChartCard config={config} />
      ) : null}
    </div>
  );
}

// Forecast-specific chart panel: shows rank-1 chart by default with algorithm filter pills.
function ForecastChartPanel({ chartConfigs, comparisonMetricRows }) {
  const allModelConfigs = useMemo(
    () => chartConfigs.filter((c) => c.key !== "forecast-breakdown"),
    [chartConfigs]
  );
  const modelConfigs = useMemo(() => {
    if (!FORECAST_SHOW_TOP_ONLY) return allModelConfigs;
    if (comparisonMetricRows && comparisonMetricRows.length) {
      const top = comparisonMetricRows[0];
      const rank1ChartId = `forecast-${top.modelKey.replace(/_/g, "-")}`;
      const rank1Config = allModelConfigs.find((c) => c.key === rank1ChartId);
      if (rank1Config) return [rank1Config];
    }
    return allModelConfigs.slice(0, 1);
  }, [allModelConfigs, comparisonMetricRows]);
  const breakdownConfig = useMemo(
    () => chartConfigs.find((c) => c.key === "forecast-breakdown") || null,
    [chartConfigs]
  );

  // Determine rank-1 chart key from comparison metrics
  const rank1Key = useMemo(() => {
    if (comparisonMetricRows && comparisonMetricRows.length) {
      const top = comparisonMetricRows[0];
      const chartId = `forecast-${top.modelKey.replace(/_/g, "-")}`;
      const match = modelConfigs.find((c) => c.key === chartId);
      if (match) return match.key;
    }
    return modelConfigs[0]?.key || null;
  }, [comparisonMetricRows, modelConfigs]);

  const [activeKey, setActiveKey] = useState(null);
  const resolvedKey = activeKey || rank1Key;
  const activeConfig = modelConfigs.find((c) => c.key === resolvedKey) || modelConfigs[0] || null;

  if (!modelConfigs.length) return null;

  return (
    <div className="forecast-chart-panel">
      {!FORECAST_SHOW_TOP_ONLY ? (
        <div className="forecast-chart-toolbar">
          <span className="forecast-chart-toolbar-label">Algorithm</span>
          <div className="forecast-algo-pills">
            {modelConfigs.map((cfg) => {
              const isActive = cfg.key === resolvedKey;
              const metricRow = comparisonMetricRows?.find(
                (r) => `forecast-${r.modelKey.replace(/_/g, "-")}` === cfg.key
              );
              const rank = metricRow?.rank;
              const label = cfg.title
                .replace(" Forecast + Tail Backtest (Monthly)", "")
                .replace(" Forecast + Tail Backtest", "")
                .trim();
              return (
                <button
                  key={cfg.key}
                  type="button"
                  className={`forecast-algo-pill${isActive ? " active" : ""}`}
                  onClick={() => setActiveKey(cfg.key)}
                >
                  {label}
                  {rank === 1 ? <span className="pill-rank1"> ★1</span> : null}
                </button>
              );
            })}
          </div>
        </div>
      ) : null}
      {activeConfig ? <ChartCard key={activeConfig.key} config={activeConfig} hideTitle /> : null}
      {breakdownConfig ? <ChartCard key={breakdownConfig.key} config={breakdownConfig} hideTitle /> : null}
    </div>
  );
}

function formatResultValue(value) {
  if (value === null || value === undefined) {
    return "";
  }
  if (typeof value === "number" && Number.isFinite(value)) {
    return value.toLocaleString(undefined, { maximumFractionDigits: 2 });
  }
  if (typeof value === "string") {
    const numeric = Number(value.trim());
    if (value.trim() !== "" && Number.isFinite(numeric)) {
      return numeric.toLocaleString(undefined, { maximumFractionDigits: 2 });
    }
  }
  return String(value);
}

function ResultSection({ title, meta, children }) {
  return (
    <div className="result-section">
      <div className="result-header">
        <span className="result-title">{title}</span>
        {meta ? <span className="result-meta">{meta}</span> : null}
      </div>
      <div className="result-body">{children}</div>
    </div>
  );
}

function ResultStack({ message, onPick }) {
  const {
    sql,
    rows,
    chartOptions,
    forecast,
    followups,
    content,
    revealSteps,
    revealIndex,
    fromHistory,
  } = message;
  const steps = revealSteps && revealSteps.length ? revealSteps : ["answer"];
  const visibleCount =
    typeof revealIndex === "number" ? revealIndex : steps.length;
  const showStep = (step) => {
    if (fromHistory && (step === "sql" || step === "table" || step === "chart")) {
      return false;
    }
    const idx = steps.indexOf(step);
    return idx !== -1 && visibleCount >= idx + 1;
  };
  const chartConfigs = useMemo(
    () => (forecast ? buildForecastChartConfigs(forecast, rows) : []),
    [forecast, rows]
  );
  const hasOptionCharts =
    Array.isArray(chartOptions?.options) && chartOptions.options.length > 0;

  const modelLabelMap = {
    exponential_smoothing: "SES",
    arima: "ARIMA",
    sarimax: "SARIMAX",
    xgboost: "XGBoost",
    auto_arima: "AutoARIMA",
    auto_ets: "AutoETS",
    auto_theta: "AutoTheta",
    linear_trend: "Linear Trend",
  };

  const comparisonMetrics =
    forecast && forecast.comparison_metrics && typeof forecast.comparison_metrics === "object"
      ? forecast.comparison_metrics
      : {};
  const comparisonMetricRows = Object.entries(comparisonMetrics)
    .map(([modelKey, metrics]) => {
      const metricObj = metrics && typeof metrics === "object" ? metrics : {};
      return {
        modelKey,
        modelLabel: modelLabelMap[modelKey] || modelKey,
        rank: Number(metricObj.rank ?? Number.POSITIVE_INFINITY),
        mae: Number(metricObj.mae ?? NaN),
        rmse: Number(metricObj.rmse ?? NaN),
        mape: Number(metricObj.mape ?? NaN),
        smape: Number(metricObj.smape ?? NaN),
        nmae: Number(metricObj.nmae ?? NaN),
        r2: Number(metricObj.r2 ?? NaN),
      };
    })
    .sort((a, b) => {
      if (a.rank !== b.rank) return a.rank - b.rank;
      return (a.mae || Number.POSITIVE_INFINITY) - (b.mae || Number.POSITIVE_INFINITY);
    });

  return (
    <div className="result-stack">
      {showStep("sql") && sql ? (
        <details className="result-section result-collapsible">
          <summary>
            <span className="result-title">SQL Query</span>
          </summary>
          <div className="result-body">
            <pre>{sql}</pre>
          </div>
        </details>
      ) : null}
      {showStep("table") && rows && rows.length ? (
        <details className="result-section result-collapsible">
          <summary>
            <span className="result-title">Table Preview</span>
            <span className="result-meta">
              Showing {Math.min(rows.length, 50)} of {rows.length}
            </span>
          </summary>
          <div className="result-body">
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    {Object.keys(rows[0]).map((col) => (
                      <th key={col}>{col}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.slice(0, 50).map((row, idx) => (
                    <tr key={idx}>
                      {Object.keys(rows[0]).map((col) => (
                        <td key={col}>{formatResultValue(row[col])}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </details>
      ) : null}
      {showStep("forecast") && forecast && !HIDE_FORECAST_PANEL ? (
        <ResultSection title="Forecast">
          <div className="forecast-meta">
            <span>Training End: FY{forecast.training_end_fy || "-"}</span>
            <span>
              Horizon: {Array.isArray(forecast.forecast_fys) && forecast.forecast_fys.length
                ? forecast.forecast_fys.map((fy) => `FY${fy}`).join(", ")
                : "-"}
            </span>
            <span>Model: {forecast.model_type || "-"}</span>
          </div>
          {comparisonMetricRows.length ? (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Rank</th>
                    <th>MAE</th>
                    <th>RMSE</th>
                    <th>MAPE</th>
                    <th>sMAPE</th>
                    <th>NMAE</th>
                    <th>R2</th>
                  </tr>
                </thead>
                <tbody>
                  {comparisonMetricRows.map((row) => (
                    <tr key={`metric-${row.modelKey}`}>
                      <td>{row.modelLabel}</td>
                      <td>{Number.isFinite(row.rank) ? row.rank : "-"}</td>
                      <td>{Number.isFinite(row.mae) ? row.mae.toLocaleString(undefined, { maximumFractionDigits: 2 }) : "-"}</td>
                      <td>{Number.isFinite(row.rmse) ? row.rmse.toLocaleString(undefined, { maximumFractionDigits: 2 }) : "-"}</td>
                      <td>{Number.isFinite(row.mape) ? `${(row.mape * 100).toFixed(2)}%` : "-"}</td>
                      <td>{Number.isFinite(row.smape) ? `${(row.smape * 100).toFixed(2)}%` : "-"}</td>
                      <td>{Number.isFinite(row.nmae) ? `${(row.nmae * 100).toFixed(2)}%` : "-"}</td>
                      <td>{Number.isFinite(row.r2) ? row.r2.toFixed(4) : "-"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
          {Array.isArray(forecast.forecast_points) && forecast.forecast_points.length ? (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Period</th>
                    <th>Forecast</th>
                    <th>Lower</th>
                    <th>Upper</th>
                  </tr>
                </thead>
                <tbody>
                  {forecast.forecast_points.map((pt) => (
                    <tr key={pt.period}>
                      <td>{pt.period}</td>
                      <td>{Number(pt.value).toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
                      <td>{Number(pt.lower_bound).toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
                      <td>{Number(pt.upper_bound).toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
          {Array.isArray(forecast.breakdown) && forecast.breakdown.length ? (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Dimension</th>
                    <th>Value</th>
                    <th>Period</th>
                    <th>Forecast</th>
                    <th>Lower</th>
                    <th>Upper</th>
                  </tr>
                </thead>
                <tbody>
                  {forecast.breakdown.slice(0, 120).map((item, idx) => (
                    <tr key={`${item.value}-${item.period}-${idx}`}>
                      <td>{item.dimension}</td>
                      <td>{item.value}</td>
                      <td>{item.period}</td>
                      <td>{Number(item.forecast).toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
                      <td>{Number(item.lower).toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
                      <td>{Number(item.upper).toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
        </ResultSection>
      ) : null}
      {showStep("answer") && content ? (
        <ResultSection title="Insights">
          <InsightsContent text={content} />
        </ResultSection>
      ) : null}
      {showStep("chart") && (forecast ? chartConfigs.length : hasOptionCharts) ? (
        <ResultSection title="Charts">
          {forecast ? (
            <ForecastChartPanel
              chartConfigs={chartConfigs}
              comparisonMetricRows={comparisonMetricRows}
            />
          ) : (
            <ChartOptionsPanel chartOptions={chartOptions} rows={rows} />
          )}
        </ResultSection>
      ) : null}
      {showStep("followups") && followups && followups.length ? (
        <ResultSection title="Follow-up Questions">
          <div className="quick-picks">
            {followups.map((q) => (
              <button
                key={q}
                type="button"
                className="quick-pick"
                onClick={() => onPick(q)}
              >
                {q}
              </button>
            ))}
          </div>
        </ResultSection>
      ) : null}
    </div>
  );
}

function App() {
  const [email, setEmail] = useState(DEFAULT_EMAIL);
  const [accessToken, setAccessToken] = useState("");
  const [authError, setAuthError] = useState("");
  const [gateOpen, setGateOpen] = useState(true);
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState([
    {
      id: "intro",
      role: "assistant",
      content:
        "Ask a question about Revenue, Inventory, Receivables, Backlog, or Gross Margin. Include any customer, country, brand, product, or other filter naturally in your question.",
      showQuickPicks: true,
    },
  ]);
  const [isLoading, setIsLoading] = useState(false);
  const sessionId = useRef(`web-${Date.now()}`);
  const inputRef = useRef(null);
  const revealTimers = useRef([]);

  const clearAuthSession = () => {
    setAccessToken("");
    localStorage.removeItem(AUTH_STORAGE_SLOT);
    localStorage.removeItem(AUTH_EMAIL_SLOT);
    setGateOpen(true);
  };

  const refreshAccessToken = async (token) => {
    if (!token) {
      throw new Error("Missing access token");
    }
    const response = await fetch(AUTH_REFRESH_ENDPOINT, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
      },
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = await response.json();
    const nextToken = data.access_token || "";
    if (!nextToken) {
      throw new Error("Missing access token");
    }
    const nextEmail = data.email || email;
    setAccessToken(nextToken);
    if (nextEmail) {
      setEmail(nextEmail);
      localStorage.setItem(AUTH_EMAIL_SLOT, nextEmail);
    }
    localStorage.setItem(AUTH_STORAGE_SLOT, nextToken);
    return nextToken;
  };

  const fetchWithAuthRetry = async (url, init = {}, tokenOverride = null) => {
    const token = tokenOverride || accessToken;
    const headers = {
      ...(init.headers || {}),
      Authorization: `Bearer ${token}`,
    };

    let response = await fetch(url, {
      ...init,
      headers,
    });

    if (response.status !== 401) {
      return response;
    }

    try {
      const refreshedToken = await refreshAccessToken(token);
      response = await fetch(url, {
        ...init,
        headers: {
          ...(init.headers || {}),
          Authorization: `Bearer ${refreshedToken}`,
        },
      });
      return response;
    } catch {
      clearAuthSession();
      setAuthError("Session expired. Please log in again.");
      throw new Error("Authentication required");
    }
  };

  useEffect(() => {
    const savedToken = localStorage.getItem(AUTH_STORAGE_SLOT) || "";
    const savedEmail = localStorage.getItem(AUTH_EMAIL_SLOT) || "";
    if (savedEmail) {
      setEmail(savedEmail);
    }
    if (savedToken) {
      setAccessToken(savedToken);
      setGateOpen(false);
    }
    return () => {
      revealTimers.current.forEach((timerId) => clearTimeout(timerId));
      revealTimers.current = [];
    };
  }, []);

  const addMessage = (message) => {
    setMessages((prev) => [...prev, message]);
  };

  const scheduleReveal = (messageId, stepsCount) => {
    if (stepsCount <= 1) return;
    const baseDelay = 350;
    for (let step = 2; step <= stepsCount; step += 1) {
      const timerId = setTimeout(() => {
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === messageId ? { ...msg, revealIndex: step } : msg
          )
        );
      }, baseDelay * (step - 1));
      revealTimers.current.push(timerId);
    }
  };

  const createAssistantMessage = (data, options = {}) => {
    const message = {
      id: options.id || buildId(),
      role: "assistant",
      content: data.answer || "",
      sql: data.sql,
      rows: data.rows,
      chartOptions:
        data.chart_options && typeof data.chart_options === "object"
          ? data.chart_options
          : null,
      forecast: data.forecast || data.forecast_result || null,
      followups: data.followup_questions || [],
      fromHistory: Boolean(data.from_history),
      loading: Boolean(options.loading),
    };
    const steps = buildRevealSteps();
    const revealIndex =
      typeof options.revealIndex === "number"
        ? options.revealIndex
        : steps.length > 1
          ? 1
          : steps.length;
    return { ...message, revealSteps: steps, revealIndex };
  };

  const updateMessage = (messageId, updater) => {
    setMessages((prev) =>
      prev.map((msg) => (msg.id === messageId ? updater(msg) : msg))
    );
  };

  const applyStreamEvent = (messageId, event) => {
    if (!event || !event.stage) return;
    updateMessage(messageId, (msg) => {
      const next = { ...msg };
      if (event.from_history) {
        next.fromHistory = true;
      }
      let nextIndex = Math.max(msg.revealIndex || 0, stageIndex(event.stage));

      if (event.stage === "sql") {
        next.sql = event.sql || "";
      } else if (event.stage === "table") {
        next.rows = Array.isArray(event.rows) ? event.rows : [];
        next.columns = Array.isArray(event.columns) ? event.columns : next.columns;
      } else if (event.stage === "forecast") {
        next.forecast = event.forecast || null;
      } else if (event.stage === "answer") {
        next.content = event.answer || "";
      } else if (event.stage === "chart") {
        next.chartOptions =
          event.chart_options && typeof event.chart_options === "object"
            ? event.chart_options
            : null;
      } else if (event.stage === "followups") {
        next.followups = Array.isArray(event.followup_questions)
          ? event.followup_questions
          : [];
      } else if (event.stage === "status") {
        // Live "what it's doing now" label; not a reveal stage, so revealIndex is untouched.
        next.statusLabel = event.label || "";
      } else if (event.stage === "error") {
        next.content = event.error ? `Query failed: ${event.error}` : "Query failed.";
        nextIndex = Math.max(nextIndex, stageIndex("answer"));
        next.loading = false;
      } else if (event.stage === "done") {
        nextIndex = Math.max(nextIndex, STAGE_ORDER.length);
        next.loading = false;
      }

      return { ...next, revealIndex: nextIndex };
    });
  };

  const streamChat = async (messageId, question) => {
    const response = await fetchWithAuthRetry(CHAT_STREAM_ENDPOINT, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        question,
        session_id: sessionId.current,
        user_email: email,
      }),
    });

    if (!response.ok || !response.body) {
      throw new Error(`HTTP ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        try {
          const event = JSON.parse(trimmed);
          applyStreamEvent(messageId, event);
        } catch {
          continue;
        }
      }
    }

    const trailing = buffer.trim();
    if (trailing) {
      try {
        const event = JSON.parse(trailing);
        applyStreamEvent(messageId, event);
      } catch {
        return;
      }
    }
  };

  const handleSend = async (question) => {
    if (!question) return;
    addMessage({ id: buildId(), role: "user", content: question });
    setIsLoading(true);
    const assistantId = buildId();
    const placeholder = createAssistantMessage(
      { answer: "" },
      { id: assistantId, revealIndex: 0, loading: true }
    );
    addMessage(placeholder);

    try {
      await streamChat(assistantId, question);
    } catch (error) {
      try {
        const response = await fetchWithAuthRetry(CHAT_ENDPOINT, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            question,
            session_id: sessionId.current,
            user_email: email,
          }),
        });
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
        const data = await response.json();
        const assistantMessage = createAssistantMessage(data, {
          id: assistantId,
          revealIndex: 1,
        });
        updateMessage(assistantId, () => assistantMessage);
        scheduleReveal(assistantId, assistantMessage.revealSteps.length);
      } catch {
        const assistantMessage = createAssistantMessage(
          {
            answer: "Demo response: connect the API endpoint to return real answers.",
            sql:
              "SELECT FINANCIALYEAR, SUM(NETSALES_FP) AS REVENUE\n" +
              "FROM HEXA_DEV.VW_GENAI_REVENUE_SUMMARY\n" +
              `WHERE EMAILID = '${email}'\n` +
              "GROUP BY FINANCIALYEAR\n" +
              "ORDER BY FINANCIALYEAR",
            rows: [
              { FINANCIALYEAR: 2024, REVENUE: 4547496073.58 },
              { FINANCIALYEAR: 2025, REVENUE: 4750917565.83 },
              { FINANCIALYEAR: 2026, REVENUE: 4120986427.12 },
            ],
            chart_options: {
              shape: "time_1measure",
              dimensions: ["FINANCIALYEAR"],
              measures: ["REVENUE"],
              x: "FINANCIALYEAR",
              y: "REVENUE",
              series: null,
              title: "REVENUE by FINANCIALYEAR",
              options: [
                { chart_type: "line", label: "Line" },
                { chart_type: "area", label: "Area" },
                { chart_type: "bar", label: "Bar" },
                { chart_type: "table", label: "Table" },
              ],
              default: "line",
            },
            followup_questions: [
              "Break down revenue by REGION_CLUSTER for 2025",
              "Show NETSALES_PREV_FP vs NETSALES_FP for 2026",
            ],
          },
          { id: assistantId, revealIndex: 1 }
        );
        updateMessage(assistantId, () => assistantMessage);
        scheduleReveal(assistantId, assistantMessage.revealSteps.length);
      }
    } finally {
      setIsLoading(false);
    }
  };

  const handlePick = (question) => {
    setInput(question);
    if (inputRef.current) {
      inputRef.current.focus();
    }
  };

  const handleSubmit = (event) => {
    event.preventDefault();
    const question = input.trim();
    if (!question) return;
    setInput("");
    handleSend(question);
  };

  const handleGateSubmit = async (event) => {
    event.preventDefault();
    const value = email.trim() || DEFAULT_EMAIL;
    setAuthError("");
    try {
      const response = await fetch(AUTH_LOGIN_ENDPOINT, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: value }),
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const data = await response.json();
      const token = data.access_token || "";
      if (!token) {
        throw new Error("Missing access token");
      }
      setEmail(data.email || value);
      setAccessToken(token);
      localStorage.setItem(AUTH_STORAGE_SLOT, token);
      localStorage.setItem(AUTH_EMAIL_SLOT, data.email || value);
      setGateOpen(false);
    } catch {
      setAuthError("Login failed. Please check the email and try again.");
    }
  };

  return (
    <div className="app-root">
      <div className="bg-grid" />
      <main className="shell">
        {gateOpen ? (
          <section className="gate">
            <div className="gate-card">
              <div className="gate-badge">Secure entry</div>
              <h1>
                Distribution Dashboard
                <br />
                Text2SQL
              </h1>
              <p>
                Enter your email to start. Queries will always filter by
                EMAILID.
              </p>
              <form onSubmit={handleGateSubmit} className="gate-form">
                <label htmlFor="email">Email ID</label>
                <input
                  id="email"
                  name="email"
                  type="email"
                  autoComplete="email"
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  required
                />
                <button type="submit">Continue</button>
              </form>
              {authError ? <div className="gate-note">{authError}</div> : null}
              <div className="gate-note">
                Default: <span>{DEFAULT_EMAIL}</span>
              </div>
            </div>
          </section>
        ) : (
          <section className="app">
            <header className="app-header">
              <div className="brand">
                <div className="brand-mark" />
                <div className="brand-info">
                  <div className="brand-title">Distribution Text2SQL Studio</div>
                  <div className="brand-sub">Developed by Hexalytics</div>
                  <div className="brand-tags">
                    <span>Revenue</span>
                    <span>Inventory</span>
                    <span>Receivables</span>
                    <span>Backlog</span>
                    <span>Gross Margin</span>
                  </div>
                </div>
              </div>
              <div className="header-actions">
                <div className="email-chip">
                  <span>{email}</span>
                  <button type="button" onClick={() => setGateOpen(true)}>
                    Change
                  </button>
                </div>
              </div>
            </header>

            <section className="layout">
              <div className="chat-panel">
                <div className="messages">
                  {messages.map((msg) => {
                    const hasPayload =
                      msg.sql ||
                      (msg.rows && msg.rows.length) ||
                      msg.forecast ||
                      (msg.chartOptions &&
                        Array.isArray(msg.chartOptions.options) &&
                        msg.chartOptions.options.length) ||
                      (msg.followups && msg.followups.length);
                    const showSequenced =
                      msg.role === "assistant" &&
                      !msg.showQuickPicks &&
                      (hasPayload || (msg.revealIndex || 0) > 0 || msg.loading);

                    return (
                      <div
                        key={msg.id}
                        className={`message ${msg.role}${msg.loading ? " loading" : ""}`}
                      >
                        <div className="message-title">
                          {msg.role === "user" ? "You" : "Assistant"}
                        </div>
                        {showSequenced ? (
                          <div className="result-sequence">
                            <ResultStack message={msg} onPick={handlePick} />
                            {msg.loading ? (
                              <div className="loader result-loader">
                                <div className="loader-dots" aria-hidden="true">
                                  <span className="loader-dot" />
                                  <span className="loader-dot" />
                                  <span className="loader-dot" />
                                </div>
                                <span className="loader-text">
                                  {msg.statusLabel || "Generating response"}
                                </span>
                              </div>
                            ) : null}
                          </div>
                        ) : (
                          <>
                            {msg.loading ? (
                              <div className="loader">
                                <div className="loader-dots" aria-hidden="true">
                                  <span className="loader-dot" />
                                  <span className="loader-dot" />
                                  <span className="loader-dot" />
                                </div>
                                <span className="loader-text">
                                  {msg.statusLabel || "Generating response"}
                                </span>
                              </div>
                            ) : (
                              <div className="message-body">{msg.content}</div>
                            )}
                            {msg.showQuickPicks ? (
                              <div className="quick-picks">
                                {SAMPLE_QUESTIONS.map((q) => (
                                  <button
                                    key={q}
                                    type="button"
                                    className="quick-pick"
                                    onClick={() => handlePick(q)}
                                  >
                                    {q}
                                  </button>
                                ))}
                              </div>
                            ) : null}
                            {msg.followups && msg.followups.length ? (
                              <div className="quick-picks">
                                {msg.followups.map((q) => (
                                  <button
                                    key={q}
                                    type="button"
                                    className="quick-pick"
                                    onClick={() => handlePick(q)}
                                  >
                                    {q}
                                  </button>
                                ))}
                              </div>
                            ) : null}
                          </>
                        )}
                      </div>
                    );
                  })}
                </div>

                <form className="composer" onSubmit={handleSubmit}>
                  <div className="composer-left">
                    <span className="composer-label">Question</span>
                    <input
                      ref={inputRef}
                      value={input}
                      onChange={(event) => setInput(event.target.value)}
                      placeholder="e.g. Show revenue by financial year for current year"
                      autoComplete="off"
                      required
                      disabled={isLoading}
                    />
                  </div>
                  <button type="submit" disabled={isLoading}>
                    {isLoading ? "Running..." : "Send"}
                  </button>
                </form>
              </div>
            </section>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;
