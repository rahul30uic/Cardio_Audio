// Progressive enhancement: every action also works without JavaScript.
document.querySelectorAll('form[data-busy]').forEach(form => {
  form.addEventListener('submit', () => {
    const button = form.querySelector('button[type="submit"]');
    if (button) { button.disabled = true; button.textContent = form.dataset.busy; }
    const help = form.querySelector('.form-help');
    if (help) help.textContent = 'Please keep this page open while we finish.';
  });
});
const activity = document.querySelector('#activity_id');
function toggleManualFields() {
  if (!activity) return;
  document.querySelectorAll('.manual-fields input').forEach(input => {
    input.disabled = Boolean(activity.value);
  });
}
activity?.addEventListener('change', toggleManualFields);
toggleManualFields();
const progression = document.querySelector('input[name="progression"]');
function toggleProgression() {
  if (!progression) return;
  progression.disabled = document.querySelector('input[name="intent"]:checked')?.value !== 'rhythm';
  if (progression.disabled) progression.checked = false;
}
document.querySelectorAll('input[name="intent"]').forEach(input => input.addEventListener('change', toggleProgression));
toggleProgression();
window.addEventListener('pageshow', event => { if (event.persisted) window.location.reload(); });
