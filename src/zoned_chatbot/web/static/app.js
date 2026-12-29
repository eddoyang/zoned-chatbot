const $ = (id) => document.getElementById(id);

let documents = [];
let shown = null; // the page in the viewer: {document, name, page, source}
let pressed = null; // the source number that opened it
let opener = null; // where focus returns when the viewer closes

function make(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

function button(className, text, action) {
  const el = make("button", className, text);
  el.type = "button";
  el.addEventListener("click", () => action(el));
  return el;
}

async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("The app is not running. Start it in the terminal, then try again.");
  }
  if (response.ok) return response.json();
  const body = await response.json().catch(() => ({}));
  const known = typeof body.detail === "string";
  throw new Error(known ? body.detail : "That didn't work. Try again.");
}

/* Documents */

function chosen() {
  return [...document.querySelectorAll("input[data-id]:checked")].map((el) =>
    Number(el.dataset.id)
  );
}

function updateChoice() {
  const count = chosen().length;
  $("all-documents").checked = count === 0;
  $("toggle-documents").textContent = `Documents: ${count || "all"}`;
}

function documentRow(name, detail, input) {
  const row = make("label", "document");
  input.type = "checkbox";
  row.append(input, make("span", "", name));
  if (detail) row.append(make("small", "", detail));
  return row;
}

async function loadDocuments() {
  const list = $("document-list");
  list.replaceChildren(make("p", "", "Loading..."));
  try {
    documents = await request("/api/documents");
  } catch (error) {
    list.replaceChildren(
      make("p", "", error.message),
      button("link", "Try again", loadDocuments)
    );
    return;
  }

  if (!documents.length) {
    list.replaceChildren(
      make(
        "p",
        "",
        "No documents yet. Put your PDFs in the corpus folder and run the ingest " +
          "command, then reload this page."
      )
    );
    return;
  }

  const all = make("input");
  all.id = "all-documents";
  all.addEventListener("change", () => {
    document.querySelectorAll("input[data-id]").forEach((el) => (el.checked = false));
    updateChoice();
  });

  const rows = documents.map((d) => {
    const input = make("input");
    input.dataset.id = d.id;
    input.addEventListener("change", updateChoice);
    return documentRow(d.name, d.pages ? `${d.pages} pages` : "", input);
  });
  list.replaceChildren(documentRow("All documents", "", all), ...rows);
  updateChoice();
}

/* Source page */

function showPage(page) {
  const doc = documents.find((d) => d.id === shown.document);
  const last = doc?.pages ?? page;
  const { source } = shown;
  shown.page = page;

  $("viewer-name").textContent = shown.name;
  $("viewer-page").textContent = `Page ${page} of ${last}`;
  $("viewer-note").textContent = "";
  $("previous").disabled = page <= 1;
  $("next").disabled = page >= last;

  const sheet = $("sheet");
  $("frame").hidden = false;
  sheet.querySelectorAll(".mark").forEach((el) => el.remove());

  const image = $("page-image");
  image.alt = `Page ${page} of ${shown.name}`;
  image.onerror = () => {
    $("frame").hidden = true;
    $("viewer-note").textContent =
      "This page can't be shown. Check that the PDF is still in the corpus folder.";
  };
  image.onload = () => {
    if (!source || source.page !== page) return;
    if (!source.boxes.length) {
      $("viewer-note").textContent =
        "The passage is on this page, but its exact place wasn't found.";
      return;
    }
    const marks = source.boxes.map(([left, top, width, height]) => {
      const mark = make("div", "mark");
      Object.assign(mark.style, {
        left: `${left * 100}%`,
        top: `${top * 100}%`,
        width: `${width * 100}%`,
        height: `${height * 100}%`,
      });
      return mark;
    });
    sheet.append(...marks);
    showMark();
  };
  image.src = `/api/documents/${shown.document}/pages/${page}`;
}

function showMark() {
  $("sheet").querySelector(".mark")?.scrollIntoView({ block: "center", inline: "center" });
}

function setZoom(on) {
  $("sheet").classList.toggle("zoomed", on);
  $("zoom").textContent = on ? "Zoom out" : "Zoom in";
  showMark();
}

function openSource(target, from) {
  pressed?.setAttribute("aria-pressed", "false");
  pressed = from.classList.contains("number") ? from : null;
  pressed?.setAttribute("aria-pressed", "true");
  opener = from;

  shown = { document: target.document, name: target.name };
  shown.source = target.quote ? target : null;
  $("viewer-empty").hidden = true;
  $("viewer-open").hidden = false;
  $("viewer").classList.add("open");
  $("viewer").scrollTop = 0;
  showPage(target.page);
  if (matchMedia("(max-width: 900px)").matches) $("viewer-close").focus();
}

function closeSource() {
  pressed?.setAttribute("aria-pressed", "false");
  pressed = shown = null;
  $("page-image").onload = $("page-image").onerror = null;
  $("page-image").removeAttribute("src");
  $("viewer-empty").hidden = false;
  $("viewer-open").hidden = true;
  $("viewer").classList.remove("open");
  opener?.focus();
}

/* Answers */

function sourceNumber(number, source) {
  const el = button("number", number, () => openSource(source, el));
  el.setAttribute("aria-label", `Source ${number}, ${source.name}, page ${source.page}`);
  el.setAttribute("aria-pressed", "false");
  return el;
}

// Claude sometimes writes **bold**. Everything else is shown as plain text.
function addText(parent, text) {
  text.split(/\*\*(.+?)\*\*/s).forEach((piece, i) => {
    if (piece) parent.append(i % 2 ? make("strong", "", piece) : piece);
  });
}

function renderAnswer(entry, result) {
  if (result.refused) {
    entry.append(make("p", "answer", "This isn't covered in your documents."));
    if (result.closest.length) {
      const list = make("ul", "closest");
      for (const place of result.closest) {
        const item = make("li");
        item.append(
          button("link", `${place.name}, page ${place.page}`, (el) =>
            openSource(place, el)
          )
        );
        list.append(item);
      }
      entry.append(make("h3", "", "Closest passages found"), list);
    }
    return;
  }

  const answer = make("div", "answer");
  const doubts = [];
  for (const part of result.parts) {
    const body = part.text.trimEnd();
    addText(answer, body);
    for (const n of part.sources) {
      answer.append(sourceNumber(n, result.sources[n - 1]));
    }
    if (!part.verified) {
      answer.append(make("span", "doubt", "Not verified"));
      doubts.push(body.trim());
    }
    answer.append(part.text.slice(body.length));
  }
  entry.append(answer);

  if (doubts.length) {
    const box = make("div", "doubts");
    box.append(
      make("p", "", "The sources don't clearly back this up, so check it yourself:")
    );
    for (const text of doubts) box.append(make("p", "", `"${text}"`));
    entry.append(box);
  }

  const list = make("ol", "sources");
  result.sources.forEach((source, i) => {
    const item = make("li");
    const place = make("span", "place", `${source.name}, ${pageText(source)}`);
    item.append(sourceNumber(i + 1, source), place, make("blockquote", "", source.quote));
    list.append(item);
  });
  entry.append(make("h3", "", "Sources"), list);
}

function pageText(source) {
  return source.pages.startsWith("pp.")
    ? `pages ${source.pages.slice(3).replace("-", " to ")}`
    : `page ${source.page}`;
}

/* Asking */

async function askQuestion(event) {
  event.preventDefault();
  const box = $("question");
  const question = box.value.trim();
  if (!question || $("ask").disabled) return;

  $("welcome").hidden = true;
  const entry = make("article", "entry");
  const waiting = make("p", "quiet", "Finding and checking the answer...");
  entry.append(make("p", "question", question), waiting);
  $("log").append(entry);
  entry.scrollIntoView({ block: "start" });

  $("ask").disabled = true;
  box.value = "";
  try {
    const result = await request("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, documents: chosen() }),
    });
    waiting.remove();
    renderAnswer(entry, result);
  } catch (error) {
    waiting.textContent = error.message;
    // Give the question back, unless another one has been started
    if (!box.value) box.value = question;
  } finally {
    $("ask").disabled = false;
    entry.scrollIntoView({ block: "start" });
  }
}

$("form").addEventListener("submit", askQuestion);
$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) askQuestion(event);
});
$("previous").addEventListener("click", () => showPage(shown.page - 1));
$("next").addEventListener("click", () => showPage(shown.page + 1));
$("zoom").addEventListener("click", () =>
  setZoom(!$("sheet").classList.contains("zoomed"))
);
$("viewer-close").addEventListener("click", closeSource);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && shown) closeSource();
});
$("toggle-documents").addEventListener("click", () => {
  const open = $("documents").classList.toggle("open");
  $("toggle-documents").setAttribute("aria-expanded", open);
});

loadDocuments();
