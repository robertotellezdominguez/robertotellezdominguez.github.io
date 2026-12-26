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

-- hidden code (echo: false), a display:none block, or the menus Quarto adds to each page
local function is_hidden(el)
  return el.classes:includes("hidden") or (el.attributes["style"] or ""):gsub("%s", ""):find("display:none", 1, true) ~= nil
end

-- The words and the figures to read on the page; each formula counts as one word.
-- Not counted: code, raw HTML, hidden blocks, the reading-time box itself, and
-- collapsible callouts with all they contain.
-- When this filter runs, Quarto has already turned each callout into a node of its own,
-- without the attribute `collapse`: a first pass (see the end of the file) notes the ids
-- of the collapsible ones here.
local collapsible = {}

local function note_collapsible(c)
  if tostring(c.collapse) == "true" then
    collapsible[c.__quarto_custom_node.attributes["__quarto_custom_id"]] = true
  end
end

local function measure(blocks)
  local function skip() return {} end
  local visible = pandoc.Blocks(blocks):walk({
    Div = function(d)
      if d.classes:includes("meta") or is_hidden(d)
         or collapsible[d.attributes["__quarto_custom_id"] or ""] then return {} end
    end,
    CodeBlock = skip,
    RawBlock = skip,
    RawInline = skip,
    Math = function() return pandoc.Str("formula") end,
  })

  local words, figures = 0, 0
  local function count(el)
    for _ in pandoc.utils.stringify(el):gmatch("%S+") do words = words + 1 end
  end
  visible:walk({
    Para = count,
    Plain = count,
    Header = count,
    Image = function() figures = figures + 1 end,
  })
  return words, figures
end

local function reading_time_block(minutes)
  local unit = minutes == 1 and "minute" or "minutes"
  return pandoc.Div({ pandoc.Para({ pandoc.Str("Reading time: about " .. minutes .. " " .. unit) }) },
                    pandoc.Attr("", { "meta" }))
end

-- 4. never two "Code" boxes in a row: when no text stands between two boxes, the
--    code of the second goes into the first one, so a run of cells shows one box.
--    Hidden code (echo: false, or inside a display:none block) is left alone.
local function is_scope(d)   -- a callout: its boxes are not mixed with those outside
  for _, c in ipairs(d.classes) do if c:match("^callout") then return true end end
  return d.attributes["__quarto_custom_type"] == "Callout"
end

local function is_code(b, in_details)
  return b.t == "CodeBlock" and not is_hidden(b) and b.attributes["code-fold"] ~= "false"
         and (in_details or b.classes:includes("cell-code"))
end

-- Walks the page in reading order. `code` is called on each visible code block, with
-- the number of the box it is in, and returns what to put there; `text` is called
-- wherever something to read ends a run of boxes.
local function walk_boxes(list, st, code, text)
  local out = pandoc.List()
  for _, b in ipairs(list) do
    if b.t == "Div" and is_hidden(b) then
      out:insert(b)
    elseif b.t == "Div" then
      if is_scope(b) then text() end
      if not (b.classes:includes("cell-output") or b.classes:includes("quarto-figure")) or st.open then
        b.content = walk_boxes(b.content, st, code, text)
      end
      if is_scope(b) then text() end
      out:insert(b)
    elseif b.t == "RawBlock" and b.text:match("<details[^>]*code%-fold") then
      out:insert(b)
      st.box, st.open, st.left = st.box + 1, #out, 0
    elseif b.t == "RawBlock" and st.open and b.text:match("</details>") then
      if st.left > 0 then out:insert(b) else while #out >= st.open do out:remove() end end
      st.open = nil
    elseif is_code(b, st.open) then
      if not st.open then st.box = st.box + 1 end
      local r = code(b, st.box, st.open ~= nil)
      st.left = (st.left or 0) + #r
      out:extend(r)
    else
      if not st.open and b.t ~= "RawBlock" and b.t ~= "Figure"
         and pandoc.utils.stringify(b):match("%S") then text() end
      out:insert(b)
    end
  end
  return out
end

local function join_code_boxes(blocks)
  -- first walk: runs[n] is the code of the box n, with that of the boxes joined to it
  local runs, target, current = {}, {}, nil
  walk_boxes(pandoc.Blocks(blocks):clone(), { box = 0 }, function(b, n)
    if not target[n] then
      if not current then current = n; runs[n] = pandoc.List() end
      target[n] = current
    end
    local run, lang = runs[target[n]], b.classes[1]
    local last = run[#run]
    if last and last.classes[1] == lang then
      last.text = last.text:gsub("%s+$", "") .. "\n\n" .. b.text:gsub("^\n+", "")
    else
      run:insert(b:clone())
    end
    return pandoc.List({ b })
  end, function() current = nil end)

  -- second walk: the first box of a run gets all its code, the others disappear
  local written = {}
  return walk_boxes(blocks, { box = 0 }, function(b, n, in_details)
    if target[n] ~= n or written[n] then return pandoc.List() end
    written[n] = true
    local run = runs[n]
    if in_details or #run == 1 then return run end
    -- a cell folds each of its code blocks apart: several languages need one common box
    local box = pandoc.List({ pandoc.RawBlock("html", '<details class="code-fold"><summary>Code</summary>') })
    for _, c in ipairs(run) do box:insert(pandoc.CodeBlock(c.text, pandoc.Attr("", { c.classes[1] }))) end
    box:insert(pandoc.RawBlock("html", "</details>"))
    return box
  end, function() end)
end

local function entry(doc)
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
  doc.blocks = join_code_boxes(blocks)
  return doc
end

return {
  { Callout = note_collapsible },
  { Pandoc = entry },
}
