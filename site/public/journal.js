// Keep all evidence readable when scripts are unavailable.
document.querySelectorAll('[data-switch]').forEach(figure => {
  const controls = figure.querySelector('.choices')
  const buttons = [...controls.children]
  const views = [...figure.querySelectorAll('[data-view]')]
  function show(index) {
    const expanded = views.some(view => view.querySelector('details[open]'))
    buttons.forEach((button, i) => {
      button.setAttribute('aria-pressed', String(i === index))
      views[i].hidden = i !== index
      const details = views[i].querySelector('details')
      if (details) details.open = expanded && i === index
    })
  }
  buttons.forEach((button, index) => button.addEventListener('click', () => show(index)))
  show(0)
  controls.hidden = false
  figure.classList.add('interactive')
})
