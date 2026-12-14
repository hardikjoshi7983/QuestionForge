const input = document.getElementById("pdfFiles");
const dropzone = document.getElementById("dropzone");
const fileList = document.getElementById("fileList");
let selectedFiles = [];

function formatSize(bytes) {
  return bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(0)} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}
function renderFiles() {
  fileList.innerHTML = "";
  if (!selectedFiles.length) {
    fileList.innerHTML = '<div class="empty-files">No documents added yet.</div>';
    return;
  }
  selectedFiles.forEach((file, index) => {
    const row = document.createElement("div");
    row.className = "file-row";
    const name = document.createElement("span");
    name.className = "file-name";
    name.textContent = file.name;
    const size = document.createElement("small");
    size.textContent = formatSize(file.size);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "remove-file";
    remove.textContent = "×";
    remove.setAttribute("aria-label", `Remove ${file.name}`);
    remove.addEventListener("click", () => {
      selectedFiles.splice(index, 1);
      syncInput();
      renderFiles();
    });
    row.append(name, size, remove);
    fileList.appendChild(row);
  });
}
function syncInput() {
  const transfer = new DataTransfer();
  selectedFiles.forEach(file => transfer.items.add(file));
  input.files = transfer.files;
}
function addFiles(files) {
  [...files].forEach(file => {
    if (file.type !== "application/pdf" && !file.name.toLowerCase().endsWith(".pdf")) return;
    if (!selectedFiles.some(existing => existing.name === file.name && existing.size === file.size)) selectedFiles.push(file);
  });
  const total = selectedFiles.reduce((sum, file) => sum + file.size, 0);
  if (total > 40 * 1024 * 1024) {
    alert("The combined PDF size must be 40 MB or less.");
    selectedFiles = [];
  }
  syncInput();
  renderFiles();
}
input.addEventListener("change", event => addFiles(event.target.files));
["dragenter", "dragover"].forEach(name => dropzone.addEventListener(name, event => {
  event.preventDefault(); dropzone.classList.add("drag-active");
}));
["dragleave", "drop"].forEach(name => dropzone.addEventListener(name, event => {
  event.preventDefault(); dropzone.classList.remove("drag-active");
}));
dropzone.addEventListener("drop", event => addFiles(event.dataTransfer.files));

const countInputs = document.querySelectorAll(".count-input");
function updateTotals() {
  let questions = 0, marks = 0;
  countInputs.forEach(input => {
    const count = Math.max(0, Number(input.value) || 0);
    questions += count;
    marks += count * Number(input.dataset.mark);
  });
  document.getElementById("totalQuestions").textContent = questions;
  document.getElementById("totalMarks").textContent = marks;
}
countInputs.forEach(input => input.addEventListener("input", updateTotals));
updateTotals();

document.getElementById("paperForm").addEventListener("submit", event => {
  if (!selectedFiles.length) {
    event.preventDefault();
    alert("Please add at least one PDF.");
    return;
  }
  if (![...countInputs].some(input => Number(input.value) > 0)) {
    event.preventDefault();
    alert("Please select at least one question.");
    return;
  }
  const button = document.getElementById("generateBtn");
  button.disabled = true;
  button.innerHTML = '<span class="spinner"></span> Building your question paper...';
});
