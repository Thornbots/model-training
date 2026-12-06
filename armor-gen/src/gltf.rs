//! Minimal glTF 2.0 writer (JSON + external .bin buffers).
use std::path::Path;

use anyhow::Result;
use serde_json::{json, Value};

use crate::mesh::Mesh;

pub struct Material {
    pub name: String,
    pub base_color: [f64; 4],
    pub roughness: f64,
    pub metallic: f64,
    pub emissive: [f64; 3],
    pub emissive_strength: f64,
    /// Image URI relative to the .gltf; used as base colour (and emission if emissive).
    pub texture: Option<String>,
    pub emissive_texture: bool,
}

pub struct Part<'a> {
    pub name: &'a str,
    pub mesh: &'a Mesh,
    pub material: usize,
    /// Index into `Document::buffers`.
    pub buffer: usize,
}

/// One binary buffer; several documents may share the same file.
pub struct Buffer {
    pub uri: String,
    pub bytes: Vec<u8>,
}

#[derive(Default)]
pub struct Layout {
    views: Vec<Value>,
    accessors: Vec<Value>,
}

fn align(bytes: &mut Vec<u8>) {
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
}

impl Layout {
    fn push(&mut self, buffers: &mut [Buffer], buffer: usize, data: &[u8], target: u32, accessor: Value) -> usize {
        let b = &mut buffers[buffer].bytes;
        align(b);
        let offset = b.len();
        b.extend_from_slice(data);
        self.views
            .push(json!({"buffer": buffer, "byteOffset": offset, "byteLength": data.len(), "target": target}));
        let mut acc = accessor;
        acc["bufferView"] = json!(self.views.len() - 1);
        self.accessors.push(acc);
        self.accessors.len() - 1
    }
}

fn f32_bytes<const N: usize>(v: &[[f32; N]]) -> Vec<u8> {
    v.iter().flat_map(|a| a.iter().flat_map(|x| x.to_le_bytes())).collect()
}

/// Build the glTF JSON; mesh data is appended to `buffers`. One node per part,
/// identity transforms, so vertex coordinates are the panel frame.
pub fn document(parts: &[Part], materials: &[Material], buffers: &mut [Buffer], extras: Value) -> Value {
    let mut layout = Layout::default();
    let mut meshes = vec![];
    let mut nodes = vec![];
    for part in parts {
        let m = part.mesh;
        let (lo, hi) = m.bounds();
        let pos = layout.push(
            buffers,
            part.buffer,
            &f32_bytes(&m.positions),
            34962,
            json!({"componentType": 5126, "count": m.positions.len(), "type": "VEC3", "min": lo, "max": hi}),
        );
        let mut attrs = json!({"POSITION": pos});
        if !m.normals.is_empty() {
            attrs["NORMAL"] = json!(layout.push(
                buffers,
                part.buffer,
                &f32_bytes(&m.normals),
                34962,
                json!({"componentType": 5126, "count": m.normals.len(), "type": "VEC3"})
            ));
        }
        if !m.uvs.is_empty() {
            attrs["TEXCOORD_0"] = json!(layout.push(
                buffers,
                part.buffer,
                &f32_bytes(&m.uvs),
                34962,
                json!({"componentType": 5126, "count": m.uvs.len(), "type": "VEC2"})
            ));
        }
        let idx_bytes: Vec<u8> = m.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let idx = layout.push(
            buffers,
            part.buffer,
            &idx_bytes,
            34963,
            json!({"componentType": 5125, "count": m.indices.len(), "type": "SCALAR"}),
        );
        meshes.push(json!({"name": part.name, "primitives": [{"attributes": attrs, "indices": idx, "material": part.material}]}));
        nodes.push(json!({"name": part.name, "mesh": meshes.len() - 1}));
    }
    let mut images = vec![];
    let mut textures = vec![];
    let mats: Vec<Value> = materials
        .iter()
        .map(|mat| {
            let mut pbr = json!({"baseColorFactor": mat.base_color, "roughnessFactor": mat.roughness, "metallicFactor": mat.metallic});
            let mut out = json!({"name": mat.name, "emissiveFactor": mat.emissive});
            if let Some(uri) = &mat.texture {
                images.push(json!({"uri": uri}));
                textures.push(json!({"source": images.len() - 1, "sampler": 0}));
                pbr["baseColorTexture"] = json!({"index": textures.len() - 1});
                if mat.emissive_texture {
                    out["emissiveTexture"] = json!({"index": textures.len() - 1});
                }
            }
            out["pbrMetallicRoughness"] = pbr;
            if mat.emissive_strength != 1.0 {
                out["extensions"] = json!({"KHR_materials_emissive_strength": {"emissiveStrength": mat.emissive_strength}});
            }
            out
        })
        .collect();
    let uses_strength = materials.iter().any(|m| m.emissive_strength != 1.0);
    let mut doc = json!({
        "asset": {"version": "2.0", "generator": "armor-gen"},
        "scene": 0,
        "scenes": [{"name": "armor_panel", "nodes": (0..nodes.len()).collect::<Vec<_>>()}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": mats,
        "accessors": layout.accessors,
        "bufferViews": layout.views,
        "buffers": buffers.iter().map(|b| json!({"uri": b.uri, "byteLength": b.bytes.len()})).collect::<Vec<_>>(),
        "extras": extras,
    });
    if !images.is_empty() {
        doc["images"] = json!(images);
        doc["textures"] = json!(textures);
        // LINEAR / LINEAR_MIPMAP_LINEAR, clamp to edge.
        doc["samplers"] = json!([{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]);
    }
    if uses_strength {
        doc["extensionsUsed"] = json!(["KHR_materials_emissive_strength"]);
    }
    doc
}

pub fn write(path: &Path, doc: &Value) -> Result<()> {
    std::fs::write(path, serde_json::to_string_pretty(doc)? + "\n")?;
    Ok(())
}
