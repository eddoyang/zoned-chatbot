const $ = (id) => document.getElementById(id);

let collections = [];
let documents = [];
let asking = null; // the collection the current topic is about
let renaming = null; // the collection being renamed, if any
let polling = null; // the timer that checks on uploads
let shown = null; // the page in the viewer: {document, name, page, last, source}
let pressed = null; // the source number that opened it
let opener = null; // where focus returns when the viewer closes
let earlier = []; // questions a follow-up can refer to, in full. Never answers.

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
  if (response.status === 204) return null;
  if (response.ok) return response.json();
  const body = await response.json().catch(() => ({}));
  const known = typeof body.detail === "string";
  throw new Error(known ? body.detail : "That didn't work. Try again.");
}

// A button that asks "are you sure" in place before doing anything
function removal(className, label, question, action) {
  const holder = make("div");
  const ask = button(className, label, () => {
    const sure = button("", label, async () => {
      sure.disabled = true;
      try {
        await action();
      } catch (error) {
        holder.replaceChildren(ask);
        note(error.message);
      }
    });
    const cancel = button("", "Cancel", () => {
      holder.replaceChildren(ask);
      ask.focus();
    });
    const pair = make("div", "pair");
    pair.append(sure, cancel);
    const box = make("div", "confirm");
    box.append(make("p", "", question), pair);
    holder.replaceChildren(box);
    cancel.focus();
  });
  holder.append(ask);
  return holder;
}

function note(text) {
  $("library-note").textContent = text;
}

/* Collections */

const current = () => collections.find((c) => c.id === Number($("collection").value));

function remember(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Private windows may not allow it. The app works without.
  }
}

function remembered(key) {
  try {
    return Number(localStorage.getItem(key));
  } catch {
    return 0;
  }
}

async function loadCollections(wanted) {
  try {
    collections = await request("/api/collections");
  } catch (error) {
    $("document-list").replaceChildren(
      make("p", "", error.message),
      button("link", "Try again", () => loadCollections(wanted))
    );
    return;
  }
  const options = collections.map((c) => {
    const option = make("option", "", c.name);
    option.value = c.id;
    return option;
  });
  $("collection").replaceChildren(...options);

  const pick = [wanted, remembered("collection")].find((id) => collections.some((c) => c.id === id));
  // With nothing remembered, open one that has something in it
  const full = collections.find((c) => c.documents > 0) ?? collections[0];
  $("collection").value = pick ?? full?.id;
  await openCollection();
}

async function openCollection() {
  const collection = current();
  note("");
  if (!collection) return;
  remember("collection", collection.id);
  if (collection.id !== asking) newTopic(`Now asking ${collection.name}`);
  asking = collection.id;
  documents = [];
  $("document-list").replaceChildren(make("p", "", "Loading..."));
  $("upload-list").replaceChildren();
  $("editing").hidden = collection.locked;
  if (renaming && renaming !== collection) toggleNew(false);
  showDelete(collection);
  await loadDocuments();
}

function showDelete(collection) {
  $("delete-collection").replaceChildren(
    removal(
      "link",
      "Delete collection",
      `Delete ${collection.name} and every document in it?`,
      async () => {
        await request(`/api/collections/${collection.id}`, { method: "DELETE" });
        await loadCollections();
      }
    )
  );
}

async function saveCollection(event) {
  event.preventDefault();
  const name = $("new-name").value.trim();
  if (!name) return;
  if (renaming) await renameCollection(renaming, name);
  else await createCollection(name);
}

const sendName = (url, method, name) =>
  request(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });

// Only the name changes, so ticked documents and the topic stay as they are
async function renameCollection(collection, name) {
  try {
    const saved = await sendName(`/api/collections/${collection.id}`, "PATCH", name);
    collection.name = saved.name;
    for (const option of $("collection").options) {
      if (Number(option.value) === collection.id) option.textContent = saved.name;
    }
    if (current() !== collection) return;
    showDelete(collection);
    toggleNew(false);
    $("rename").focus();
  } catch (error) {
    note(error.message);
  }
}

async function createCollection(name) {
  const editing = !$("editing").hidden;
  $("editing").hidden = true; // or files could go to the collection still open
  try {
    const made = await sendName("/api/collections", "POST", name);
    toggleNew(false);
    await loadCollections(made.id);
    $("add").focus();
  } catch (error) {
    $("editing").hidden = !editing;
    note(error.message);
  }
}

// The same small form names a new collection or renames the open one
function toggleNew(open, collection = null) {
  renaming = collection;
  $("new-form").hidden = !open;
  $("new-collection").disabled = $("rename").disabled = open;
  $("new-name").value = collection?.name ?? "";
  $("new-save").textContent = collection ? "Rename" : "Create";
  if (open) $("new-name").select();
  else note("");
}

/* Documents */

function chosen() {
  return [...document.querySelectorAll("input[data-id]:checked")].map((el) =>
    Number(el.dataset.id)
  );
}

function updateChoice() {
  const all = $("all-documents");
  if (all) all.checked = chosen().length === 0;
}

function documentRow(name, detail, input) {
  const row = make("label", "document");
  input.type = "checkbox";
  row.append(input, make("span", "", name));
  if (detail) row.append(make("small", "", detail));
  return row;
}

function renderDocuments(collection) {
  const list = $("document-list");
  const ticked = new Set(chosen());
  if (!documents.length) {
    list.replaceChildren(
      make(
        "p",
        "",
        collection.locked
          ? "No documents yet. This collection is filled from the terminal."
          : "No documents yet. Add a PDF to ask about it."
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
    input.checked = ticked.has(d.id);
    input.addEventListener("change", updateChoice);
    const row = make("div", "row");
    row.append(documentRow(d.name, d.pages ? `${d.pages} pages` : "", input));
    if (!collection.locked) {
      row.append(
        removal("link", "Remove", "Remove this document?", async () => {
          await request(`/api/documents/${d.id}`, { method: "DELETE" });
          if (shown?.document === d.id) closeSource();
          await loadDocuments();
        })
      );
    }
    return row;
  });
  list.replaceChildren(documentRow("All documents", "", all), ...rows);
  updateChoice();
}

function renderUploads(uploads) {
  const rows = uploads.map((u) => {
    const row = make("div", u.state === "failed" ? "upload failed" : "upload", u.name);
    const states = {
      waiting: "Waiting to be read",
      reading: "Being read. Long documents, or many charts, can take a while.",
      failed: u.message,
    };
    row.append(make("small", "", states[u.state]));
    if (u.state === "failed") {
      row.append(
        button("link", "Dismiss", async () => {
          await request(`/api/uploads/${u.id}`, { method: "DELETE" }).catch(() => {});
          await loadDocuments();
        })
      );
    }
    return row;
  });
  $("upload-list").replaceChildren(...rows);
}

async function loadDocuments() {
  clearTimeout(polling);
  const collection = current();
  let result;
  try {
    result = await request(`/api/collections/${collection.id}/documents`);
  } catch (error) {
    if (current() !== collection) return;
    $("document-list").replaceChildren(
      make("p", "", error.message),
      button("link", "Try again", loadDocuments)
    );
    return;
  }
  if (current() !== collection) return; // switched while waiting

  // Only redraw what changed, so a half-made choice isn't lost every few seconds
  if (
    !$("all-documents") ||
    JSON.stringify(result.documents) !== JSON.stringify(documents)
  ) {
    documents = result.documents;
    renderDocuments(collection);
  }
  const uploads = JSON.stringify(result.uploads);
  if ($("upload-list").dataset.shown !== uploads || !$("upload-list").children.length) {
    $("upload-list").dataset.shown = uploads;
    renderUploads(result.uploads);
  }
  if (result.uploads.some((u) => u.state !== "failed")) {
    polling = setTimeout(loadDocuments, 3000);
  }
}

async function addFiles() {
  const collection = current();
  const files = [...$("files").files];
  $("files").value = "";
  const problems = [];
  $("add").disabled = true;
  // Someone may open another collection while files are still being sent
  const tell = (text) => current() === collection && note(text);
  for (const [i, file] of files.entries()) {
    tell(files.length > 1 ? `Adding ${i + 1} of ${files.length}...` : "Adding...");
    try {
      await request(
        `/api/collections/${collection.id}/documents?name=${encodeURIComponent(file.name)}`,
        { method: "POST", headers: { "Content-Type": "application/pdf" }, body: file }
      );
      if (current() === collection) await loadDocuments();
    } catch (error) {
      problems.push(`${file.name}: ${error.message}`);
    }
  }
  $("add").disabled = false;
  tell(problems.join("\n"));
}

/* Source page */

function showPage(page) {
  const { source, last } = shown;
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
      "This page can't be shown. The document may have been removed.";
  };
  image.onload = () => {
    if (!source || source.page !== page) return;
    if (!source.boxes.length) {
      $("viewer-note").textContent = source.chart
        ? "The chart is on this page. Check the figures against it."
        : "The passage is on this page, but its exact place wasn't found.";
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

  shown = { document: target.document, name: target.name, last: target.last };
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
    item.append(sourceNumber(i + 1, source), place);
    if (source.chart) {
      item.append(make("p", "chart-note", "A model's description of a chart, not a quote:"));
    }
    item.append(make("blockquote", "", source.quote));
    list.append(item);
  });
  entry.append(make("h3", "", "Sources"), list);
}

function pageText(source) {
  return source.pages.startsWith("pp.")
    ? `pages ${source.pages.slice(3).replace("-", " to ")}`
    : `page ${source.page}`;
}

/* Panel widths */

const MIN_MIDDLE = 320; // the conversation always keeps at least this much
const panels = [
  { id: "documents", min: 180, grows: 1 }, // wider when dragged right
  { id: "viewer", min: 260, grows: -1 }, // wider when dragged left
];
const width = (id) => $(id).getBoundingClientRect().width;

// The widest a panel can be without squeezing the conversation
function widest({ id, min }) {
  const other = panels.find((p) => p.id !== id).id;
  return Math.max(min, innerWidth - width(other) - MIN_MIDDLE);
}

function setWidth({ id }, pixels) {
  const columns = document.querySelector(".columns");
  if (pixels) columns.style.setProperty(`--${id}`, `${Math.round(pixels)}px`);
  else columns.style.removeProperty(`--${id}`); // back to the stylesheet's
}

// Give each panel the width that was chosen, or as near as the window allows. The
// one being dragged gives way first, so it never pushes the other.
function fitPanels(dragged) {
  if (matchMedia("(max-width: 900px)").matches) return;
  for (const panel of panels) {
    setWidth(panel, panel.wanted && Math.max(panel.wanted, panel.min));
  }
  for (const panel of [...panels].sort((a, b) => (b === dragged) - (a === dragged))) {
    if (width(panel.id) > widest(panel)) setWidth(panel, widest(panel));
  }
  for (const panel of panels) {
    const divider = $(`${panel.id}-divider`);
    divider.setAttribute("aria-valuemin", panel.min);
    divider.setAttribute("aria-valuemax", Math.round(widest(panel)));
    divider.setAttribute("aria-valuenow", Math.round(width(panel.id)));
  }
}

function chooseWidth(panel, wanted) {
  panel.wanted = wanted;
  fitPanels(panel);
  if (wanted) panel.wanted = width(panel.id); // not past where it stopped
  remember(`${panel.id}-width`, panel.wanted);
}

for (const panel of panels) {
  panel.wanted = remembered(`${panel.id}-width`);
  const divider = $(`${panel.id}-divider`);
  let from = null; // where a drag began

  divider.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    event.preventDefault(); // or text gets selected along the way
    divider.setPointerCapture(event.pointerId);
    divider.classList.add("dragging");
    from = { x: event.clientX, width: width(panel.id) };
  });
  divider.addEventListener("pointermove", (event) => {
    if (!from || event.clientX === from.x) return;
    chooseWidth(panel, from.width + (event.clientX - from.x) * panel.grows);
  });
  divider.addEventListener("lostpointercapture", () => {
    from = null;
    divider.classList.remove("dragging");
  });
  divider.addEventListener("dblclick", () => chooseWidth(panel, 0));
  divider.addEventListener("keydown", (event) => {
    const step = { ArrowLeft: -20, ArrowRight: 20 }[event.key];
    if (step) chooseWidth(panel, width(panel.id) + step * panel.grows);
    else if (event.key === "Enter") chooseWidth(panel, 0);
    else return;
    event.preventDefault();
  });
}
addEventListener("resize", () => fitPanels());
fitPanels();

/* Asking */

function showTopic() {
  $("topic-note").textContent = earlier.length
    ? "You can ask a follow-up, such as \u201cwhat about 2025?\u201d"
    : "Answers come only from your documents.";
  $("new-topic").hidden = !earlier.length;
}

// Later questions stop referring to the ones above
function newTopic(text) {
  if (earlier.length) $("log").append(make("p", "topic", text));
  earlier = [];
  showTopic();
}

async function askQuestion(event) {
  event.preventDefault();
  const box = $("question");
  const question = box.value.trim();
  const topic = earlier; // a new topic may start while this one is being answered
  if (!question || $("ask").disabled || !current()) return;

  $("welcome").hidden = true;
  const entry = make("article", "entry");
  const waiting = make("p", "quiet", "Finding and checking the answer...");
  const claude = $("writer").value === "claude";
  entry.append(make("p", "question", question), waiting);
  $("log").append(entry);
  entry.scrollIntoView({ block: "start" });

  $("ask").disabled = true;
  box.value = "";
  try {
    const result = await request("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        collection: current()?.id,
        documents: chosen(),
        earlier: topic.slice(-10),
        claude,
      }),
    });
    waiting.remove();
    topic.push(result.question);
    showTopic();
    if (result.question !== question) {
      entry.append(make("p", "quiet full", `Searched for: ${result.question}`));
    }
    renderAnswer(entry, result);
    if (claude) entry.append(make("p", "quiet by", "Written and checked by Claude."));
  } catch (error) {
    waiting.textContent = error.message;
    // Give the question back, unless another one has been started
    if (!box.value) box.value = question;
  } finally {
    $("ask").disabled = false;
    entry.scrollIntoView({ block: "start" });
  }
}

// Who writes the answer decides where the question and its passages go. It's back to
// the local model after a reload, so nothing is sent because of an old choice.
function showWriter() {
  const claude = $("writer").value === "claude";
  $("where").hidden = claude;
  $("where-claude").hidden = !claude;
}
$("writer").value = "local"; // some browsers put back the last choice
$("writer").addEventListener("change", showWriter);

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

$("new-topic").addEventListener("click", () => {
  newTopic("New topic");
  $("question").focus();
});

$("collection").addEventListener("change", openCollection);
$("new-collection").addEventListener("click", () => toggleNew(true));
$("new-cancel").addEventListener("click", () => {
  const back = renaming ? "rename" : "new-collection";
  toggleNew(false);
  $(back).focus();
});
$("rename").addEventListener("click", () => toggleNew(true, current()));
$("new-form").addEventListener("submit", saveCollection);
$("add").addEventListener("click", () => $("files").click());
$("files").addEventListener("change", addFiles);

loadCollections();
