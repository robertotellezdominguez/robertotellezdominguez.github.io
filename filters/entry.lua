-- Entries of the blog (any page whose categories say "Theory" or "Case study").
--   1. a kind badge next to the title, with its own colour and icon;
--   2. the series name above the title becomes a link to the series page;
--   3. the reading time is estimated from the text of the page at every render,
--      so it follows the text when the text changes (no number typed by hand).

local KIND = {
  ["Theory"]   = { class = "theory",   label = "Theory" },
  ["Case study"] = { class = "case-study", label = "Case study" },
}

local ICON = {
  -- a hollow circle for theory, a filled square for case studies
  ["theory"] = '<svg class="kind-icon" width="11" height="11" viewBox="0 0 12 12" aria-hidden="true">'
            .. '<circle cx="6" cy="6" r="4.6" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>',
  ["case-study"] = '<svg class="kind-icon" width="11" height="11" viewBox="0 0 12 12" aria-hidden="true">'
              .. '<rect x="1.5" y="1.5" width="9" height="9" fill="currentColor"/></svg>',
}

local function kind_of(meta)
  if meta.categories == nil then return nil end
  for _, c in ipairs(meta.categories) do
    local k = KIND[pandoc.utils.stringify(c)]
    if k then return k end
  end
  return nil
end

-- words of the text, without code, raw HTML, the reading-time box itself;
-- each formula counts as one word; returns the words and the number of figures
-- collapsible sections (callouts with collapse="true") are not counted, nor the figures in them
local function is_collapsible(d)
  return d.attributes["collapse"] == "true"
end

local function measure(blocks)
  local figures = 0
  local text_blocks = pandoc.Blocks(blocks):walk({
    Div = function(d)
      if d.classes:includes("meta") or is_collapsible(d) then return {} end
    end,
    CodeBlock = function() return {} end,
    RawBlock = function() return {} end,
    RawInline = function() return {} end,
    Math = function() return pandoc.Str("formula") end,
  })
  pandoc.Blocks(blocks):walk({
    Div = function(d)
      if is_collapsible(d) then return {} end
    end,
    Image = function(im) figures = figures + 1 end,
  })
  local words = 0
  for _ in pandoc.utils.stringify(text_blocks):gmatch("%S+") do words = words + 1 end
  return words, figures
end

local function reading_time_block(minutes)
  local unit = minutes == 1 and "minute" or "minutes"
  return pandoc.Div({ pandoc.Para({ pandoc.Str("Reading time: about " .. minutes .. " " .. unit) }) },
                    pandoc.Attr("", { "meta" }))
end

function Pandoc(doc)
  local kind = kind_of(doc.meta)
  if kind == nil then return doc end

  -- 1. badge next to the title (the plain title stays the page title)
  if doc.meta.title then
    local plain = pandoc.utils.stringify(doc.meta.title)
    if doc.meta.pagetitle == nil then doc.meta.pagetitle = plain end
    local badge = '<span class="kind kind-' .. kind.class .. '">' .. ICON[kind.class]
               .. '<span>' .. kind.label .. '</span></span>'
    local inl = pandoc.List(doc.meta.title.c or doc.meta.title)
    inl:insert(pandoc.Space())
    inl:insert(pandoc.RawInline("html", badge))
    doc.meta.title = pandoc.MetaInlines(inl)
  end

  -- 2. the series name links to the series page (the index of this folder)
  if doc.meta.subtitle then
    local series = pandoc.utils.stringify(doc.meta.subtitle)
    doc.meta.subtitle = pandoc.MetaInlines({ pandoc.Link(series, "index.html") })
  end

  -- 3. reading time, estimated from the text
  local words, figures = measure(doc.blocks)
  local minutes = math.max(1, math.floor(words / 220 + 0.5 * figures + 0.5))
  local blocks = pandoc.List(doc.blocks)
  local placed = false
  for i, b in ipairs(blocks) do
    if b.t == "Div" and b.classes:includes("meta") then
      blocks[i] = reading_time_block(minutes)
      placed = true
      break
    end
  end
  if not placed then blocks:insert(1, reading_time_block(minutes)) end
  doc.blocks = blocks
  return doc
end
