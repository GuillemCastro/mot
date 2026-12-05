//! `mot-skills`: `SKILL.md` discovery and the skill index.
//!
//! Only the YAML frontmatter of each `SKILL.md` is read at startup; the body is
//! left for the model to open with the `read` tool when a skill applies.
//!
//! The crate knows nothing about where skill roots are: the caller passes the
//! `skills` directories ordered general to specific, and a skill in a later
//! root replaces an earlier one with the same name.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Frontmatter is never legitimately larger than this; bounds the read.
const MAX_HEADER_BYTES: u64 = 16 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    /// Path to the `SKILL.md` file.
    pub path: PathBuf,
}

/// Load skills from `roots` (general to specific). Each immediate subdirectory
/// of a root holding a `SKILL.md` is a skill. Same-name skills: the last root
/// wins. Invalid skills are reported on stderr and skipped. Sorted by name.
pub fn load(roots: &[PathBuf]) -> Vec<Skill> {
    let mut by_name = BTreeMap::new();
    for root in roots {
        let Ok(entries) = std::fs::read_dir(root) else {
            continue;
        };
        let mut found: Vec<Skill> = entries
            .filter_map(Result::ok)
            .filter_map(|e| read_skill(&e.path()))
            .collect();
        found.sort_by(|a, b| a.path.cmp(&b.path));
        for skill in found {
            by_name.insert(skill.name.clone(), skill);
        }
    }
    by_name.into_values().collect()
}

fn read_skill(dir: &Path) -> Option<Skill> {
    let path = dir.join("SKILL.md");
    let header = match read_header(&path) {
        Ok(Some(h)) => h,
        Ok(None) => return None, // not a skill directory
        Err(e) => {
            eprintln!("mot: warning: skipping skill {}: {e}", path.display());
            return None;
        }
    };
    let fields = parse_frontmatter(&header);
    let get = |key: &str| {
        fields
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let Some(description) = get("description") else {
        eprintln!(
            "mot: warning: skipping skill {}: no `description` in the frontmatter",
            path.display()
        );
        return None;
    };
    let name = get("name").or_else(|| dir.file_name().map(|n| n.to_string_lossy().into_owned()))?;
    Some(Skill {
        name,
        description,
        path,
    })
}

/// The frontmatter text between the opening and closing `---`. `Ok(None)` when
/// the file does not exist.
fn read_header(path: &Path) -> Result<Option<String>, String> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    let mut bytes = Vec::new();
    file.take(MAX_HEADER_BYTES)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&bytes);
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let mut lines = text.lines();
    if lines.next().map(str::trim_end) != Some("---") {
        return Err("no YAML frontmatter".into());
    }
    let mut header = String::new();
    for line in lines {
        if matches!(line.trim_end(), "---" | "...") {
            return Ok(Some(header));
        }
        header.push_str(line);
        header.push('\n');
    }
    Err("unterminated YAML frontmatter".into())
}

/// Top-level `key: value` pairs. Handles plain and quoted scalars, block
/// scalars (`>`, `|`) and indented continuation lines, all folded to one line.
/// Nested structures are folded into their parent key's value, which is fine
/// because only scalar fields are read.
fn parse_frontmatter(header: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, Vec<&str>)> = Vec::new();
    for line in header.lines() {
        let indented = line.starts_with([' ', '\t']);
        if !indented
            && !line.starts_with('#')
            && let Some((key, rest)) = line.split_once(':')
            && !key.is_empty()
        {
            out.push((key.trim().to_string(), vec![rest.trim()]));
        } else if indented && let Some((_, parts)) = out.last_mut() {
            parts.push(line.trim());
        }
    }
    out.into_iter()
        .map(|(key, parts)| (key, scalar(&parts)))
        .collect()
}

fn scalar(parts: &[&str]) -> String {
    let first = parts[0];
    let is_block = first.starts_with(['>', '|']);
    let rest = if is_block { &parts[1..] } else { parts };
    let joined = rest
        .iter()
        .copied()
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    unquote(&joined)
}

fn unquote(s: &str) -> String {
    let s = s.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        let mut out = String::new();
        let mut chars = s[1..s.len() - 1].chars();
        while let Some(c) = chars.next() {
            if c != '\\' {
                out.push(c);
                continue;
            }
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(other) => out.push(other),
                None => out.push('\\'),
            }
        }
        out
    } else if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        s[1..s.len() - 1].replace("''", "'")
    } else {
        s.to_string()
    }
}

/// The `SKILL.md` text after the frontmatter: the instructions proper. Text
/// without a well-formed frontmatter is returned whole.
pub fn body(text: &str) -> &str {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let Some(rest) = text.strip_prefix("---") else {
        return text;
    };
    let Some(rest) = rest.strip_prefix(['\n', '\r']) else {
        return text;
    };
    let mut offset = 0;
    for line in rest.split_inclusive('\n') {
        offset += line.len();
        if matches!(line.trim_end(), "---" | "...") {
            return rest[offset..].trim_start_matches(['\r', '\n']);
        }
    }
    text
}

/// The index as text for the model; `None` when there are no skills.
pub fn index(skills: &[Skill]) -> Option<String> {
    if skills.is_empty() {
        return None;
    }
    let mut out = String::from(
        "Available skills. Each skill is a SKILL.md file with specialised instructions. \
         When the task matches a skill's description, read its SKILL.md with the read tool \
         before proceeding. Only the name and description are shown here.",
    );
    for s in skills {
        out.push_str(&format!(
            "\n\n<skill name=\"{}\" path=\"{}\">\n{}\n</skill>",
            s.name,
            s.path.display(),
            s.description
        ));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn skill(root: &Path, dir: &str, content: &str) {
        let d = root.join(dir);
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("SKILL.md"), content).unwrap();
    }

    fn names(skills: &[Skill]) -> Vec<(&str, &str)> {
        skills
            .iter()
            .map(|s| (s.name.as_str(), s.description.as_str()))
            .collect()
    }

    #[test]
    fn reads_name_and_description_but_not_the_body() {
        let tmp = tempfile::tempdir().unwrap();
        skill(
            tmp.path(),
            "pdf",
            "---\nname: pdf\ndescription: Work with PDFs\n---\n# Body\nsecret body\n",
        );
        let skills = load(&[tmp.path().to_path_buf()]);
        assert_eq!(names(&skills), [("pdf", "Work with PDFs")]);
        assert_eq!(skills[0].path, tmp.path().join("pdf/SKILL.md"));
        assert!(!index(&skills).unwrap().contains("secret body"));
    }

    #[test]
    fn parses_quoted_folded_and_multiline_values() {
        let tmp = tempfile::tempdir().unwrap();
        skill(
            tmp.path(),
            "a",
            "---\nname: \"a\"\ndescription: >\n  first line\n  second line\nlicense: MIT\n---\n",
        );
        skill(
            tmp.path(),
            "b",
            "---\nname: 'b'\ndescription: \"say \\\"hi\\\": ok\"\n---\n",
        );
        let skills = load(&[tmp.path().to_path_buf()]);
        assert_eq!(
            names(&skills),
            [("a", "first line second line"), ("b", "say \"hi\": ok")]
        );
    }

    #[test]
    fn name_defaults_to_the_directory() {
        let tmp = tempfile::tempdir().unwrap();
        skill(tmp.path(), "fmt", "---\ndescription: Format code\n---\n");
        assert_eq!(
            names(&load(&[tmp.path().to_path_buf()])),
            [("fmt", "Format code")]
        );
    }

    #[test]
    fn invalid_skills_are_skipped() {
        let tmp = tempfile::tempdir().unwrap();
        skill(tmp.path(), "nofm", "# no frontmatter\n");
        skill(tmp.path(), "nodesc", "---\nname: nodesc\n---\n");
        skill(tmp.path(), "open", "---\ndescription: never closed\n");
        fs::create_dir_all(tmp.path().join("empty")).unwrap();
        skill(tmp.path(), "ok", "---\ndescription: fine\n---\n");
        assert_eq!(names(&load(&[tmp.path().to_path_buf()])), [("ok", "fine")]);
    }

    #[test]
    fn the_later_root_wins_a_name_collision() {
        let tmp = tempfile::tempdir().unwrap();
        let (general, specific) = (tmp.path().join("g"), tmp.path().join("s"));
        skill(&general, "x", "---\ndescription: general\n---\n");
        skill(&general, "only-g", "---\ndescription: g\n---\n");
        skill(&specific, "x", "---\ndescription: specific\n---\n");
        let skills = load(&[general, specific.clone(), tmp.path().join("missing")]);
        assert_eq!(names(&skills), [("only-g", "g"), ("x", "specific")]);
        assert_eq!(skills[1].path, specific.join("x/SKILL.md"));
    }

    #[test]
    fn index_lists_name_path_and_description() {
        assert!(index(&[]).is_none());
        let text = index(&[Skill {
            name: "pdf".into(),
            description: "Work with PDFs".into(),
            path: "/s/pdf/SKILL.md".into(),
        }])
        .unwrap();
        assert!(
            text.contains(
                "<skill name=\"pdf\" path=\"/s/pdf/SKILL.md\">\nWork with PDFs\n</skill>"
            )
        );
    }

    #[test]
    fn body_drops_the_frontmatter_only() {
        assert_eq!(
            body("---\nname: a\n---\n# Title\ntext\n"),
            "# Title\ntext\n"
        );
        assert_eq!(body("# no frontmatter\n"), "# no frontmatter\n");
        assert_eq!(body("---\nunterminated\n"), "---\nunterminated\n");
    }
}
