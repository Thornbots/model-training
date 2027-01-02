//! PyTorch's save format: a zip without compression, holding a pickle and each tensor's bytes.
use std::{
    cell::RefCell,
    collections::HashMap,
    fs::File,
    io::{BufReader, Read},
    path::Path,
    rc::Rc,
};

use tch::{Kind, Tensor};
use zip::ZipArchive;

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// What a save file can hold. Lists and dictionaries are shared, as in Python, so a copy is cheap.
#[derive(Clone, Debug)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    Tuple(Vec<Value>),
    List(Rc<RefCell<Vec<Value>>>),
    Dict(Rc<RefCell<Vec<(Value, Value)>>>),
    Tensor(Rc<Tensor>),
    /// A class or function by name; only seen while reading.
    Global(String),
    /// Where a tensor's bytes are; only seen while reading.
    Storage(Kind, String),
}

impl Value {
    pub fn list(items: impl IntoIterator<Item = Value>) -> Self {
        Self::List(Rc::new(RefCell::new(items.into_iter().collect())))
    }

    pub fn dict(items: impl IntoIterator<Item = (Value, Value)>) -> Self {
        Self::Dict(Rc::new(RefCell::new(items.into_iter().collect())))
    }

    /// Entry of a dictionary with text keys.
    pub fn get(&self, key: &str) -> Option<Value> {
        let Self::Dict(d) = self else { return None };
        let d = d.borrow();
        d.iter()
            .rev()
            .find(|(k, _)| matches!(k, Value::Text(t) if t == key))
            .map(|(_, v)| v.clone())
    }

    pub fn need(&self, key: &str) -> Result<Value, Error> {
        self.get(key)
            .ok_or_else(|| format!("the save file has no {key:?}").into())
    }

    pub fn items(&self) -> Result<Vec<(Value, Value)>, Error> {
        match self {
            Self::Dict(d) => Ok(d.borrow().clone()),
            v => Err(format!("expected a dictionary, found {v:?}").into()),
        }
    }

    pub fn int(&self) -> Result<i64, Error> {
        match self {
            Self::Int(v) => Ok(*v),
            v => Err(format!("expected a whole number, found {v:?}").into()),
        }
    }

    /// A dictionary of tensors, in the file's order.
    pub fn tensors(&self) -> Result<Vec<(String, Rc<Tensor>)>, Error> {
        self.items()?
            .into_iter()
            .map(|e| match e {
                (Self::Text(k), Self::Tensor(t)) => Ok((k, t)),
                (k, _) => Err(format!("{k:?} is not a named tensor").into()),
            })
            .collect()
    }
}

impl From<Tensor> for Value {
    fn from(v: Tensor) -> Self {
        Self::Tensor(Rc::new(v))
    }
}

const KINDS: [(&str, Kind); 10] = [
    ("FloatStorage", Kind::Float),
    ("LongStorage", Kind::Int64),
    ("HalfStorage", Kind::Half),
    ("DoubleStorage", Kind::Double),
    ("BFloat16Storage", Kind::BFloat16),
    ("IntStorage", Kind::Int),
    ("ShortStorage", Kind::Int16),
    ("CharStorage", Kind::Int8),
    ("ByteStorage", Kind::Uint8),
    ("BoolStorage", Kind::Bool),
];

/// Reads a file written by Python's `torch.save`. Only tensors and plain values; anything else is an error.
pub fn load(path: &Path) -> Result<Value, Error> {
    let mut zip = ZipArchive::new(BufReader::new(File::open(path)?))?;
    let at = zip
        .file_names()
        .find(|n| n.ends_with("/data.pkl"))
        .ok_or("no data.pkl in the save file")?
        .to_owned();
    let root = at.strip_suffix("data.pkl").unwrap().to_owned();
    let mut read = |name: &str| -> Result<Vec<u8>, Error> {
        let mut bytes = vec![];
        zip.by_name(&format!("{root}{name}"))?
            .read_to_end(&mut bytes)?;
        Ok(bytes)
    };
    let pickle = read("data.pkl")?;
    let (mut storages, mut memo, mut marks, mut stack) = (
        HashMap::<String, Tensor>::new(),
        HashMap::new(),
        vec![],
        Vec::<Value>::new(),
    );
    let mut rest = &pickle[..];
    fn take<'a>(rest: &mut &'a [u8], n: usize) -> Result<&'a [u8], Error> {
        if rest.len() < n {
            return Err("the pickle ends too early".into());
        }
        let (a, b) = rest.split_at(n);
        *rest = b;
        Ok(a)
    }
    fn word(rest: &mut &[u8]) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(take(rest, 4)?.try_into()?))
    }
    const SHORT: &str = "the pickle's stack is empty";
    loop {
        let op = take(&mut rest, 1)?[0];
        match op {
            0x80 => drop(take(&mut rest, 1)?),
            b'.' => return stack.pop().ok_or_else(|| SHORT.into()),
            b'}' => stack.push(Value::dict([])),
            b']' => stack.push(Value::list([])),
            b')' => stack.push(Value::Tuple(vec![])),
            b'N' => stack.push(Value::None),
            0x88 | 0x89 => stack.push(Value::Bool(op == 0x88)),
            b'(' => marks.push(stack.len()),
            b'K' => stack.push(Value::Int(take(&mut rest, 1)?[0].into())),
            b'M' => stack.push(Value::Int(
                u16::from_le_bytes(take(&mut rest, 2)?.try_into()?).into(),
            )),
            b'J' => stack.push(Value::Int(
                i32::from_le_bytes(take(&mut rest, 4)?.try_into()?).into(),
            )),
            0x8a => {
                let n = take(&mut rest, 1)?[0] as usize;
                let bytes = take(&mut rest, n)?;
                if n > 8 {
                    return Err("a whole number in the save file is too large".into());
                }
                let mut all = [if bytes.last().is_some_and(|b| b & 0x80 != 0) {
                    0xff
                } else {
                    0
                }; 8];
                all[..n].copy_from_slice(bytes);
                stack.push(Value::Int(i64::from_le_bytes(all)));
            }
            b'G' => stack.push(Value::Float(f64::from_be_bytes(
                take(&mut rest, 8)?.try_into()?,
            ))),
            b'X' => {
                let n = word(&mut rest)? as usize;
                stack.push(Value::Text(
                    std::str::from_utf8(take(&mut rest, n)?)?.into(),
                ));
            }
            b'c' => {
                let mut name = || -> Result<&str, Error> {
                    let n = rest
                        .iter()
                        .position(|b| *b == b'\n')
                        .ok_or("a name without an end")?;
                    let name = std::str::from_utf8(take(&mut rest, n)?)?;
                    take(&mut rest, 1)?;
                    Ok(name)
                };
                stack.push(Value::Global(format!("{} {}", name()?, name()?)));
            }
            b'q' | b'r' | b'h' | b'j' => {
                let k = if matches!(op, b'q' | b'h') {
                    take(&mut rest, 1)?[0].into()
                } else {
                    word(&mut rest)?
                };
                if matches!(op, b'q' | b'r') {
                    memo.insert(k, stack.last().ok_or(SHORT)?.clone());
                } else {
                    stack.push(
                        memo.get(&k)
                            .ok_or("the pickle refers to something it never made")?
                            .clone(),
                    );
                }
            }
            0x85..=0x87 => {
                let from = stack.len().checked_sub((op - 0x84) as usize).ok_or(SHORT)?;
                let items = stack.split_off(from);
                stack.push(Value::Tuple(items));
            }
            b't' | b'e' | b'u' => {
                let items = stack.split_off(marks.pop().ok_or(SHORT)?);
                match (op, stack.last()) {
                    (b't', _) => stack.push(Value::Tuple(items)),
                    (b'e', Some(Value::List(l))) => l.borrow_mut().extend(items),
                    (b'u', Some(Value::Dict(d))) => {
                        let mut items = items.into_iter();
                        while let (Some(k), Some(v)) = (items.next(), items.next()) {
                            d.borrow_mut().push((k, v));
                        }
                    }
                    _ => return Err("the pickle fills something that holds nothing".into()),
                }
            }
            b'a' => {
                let v = stack.pop().ok_or(SHORT)?;
                let Some(Value::List(l)) = stack.last() else {
                    return Err("no list to add to".into());
                };
                l.borrow_mut().push(v);
            }
            b's' => {
                let (v, k) = (stack.pop().ok_or(SHORT)?, stack.pop().ok_or(SHORT)?);
                let Some(Value::Dict(d)) = stack.last() else {
                    return Err("no dictionary to add to".into());
                };
                d.borrow_mut().push((k, v));
            }
            b'b' => drop(stack.pop()), // attributes of an OrderedDict: PyTorch's notes on layer versions
            b'Q' => {
                let Some(Value::Tuple(id)) = stack.pop() else {
                    return Err("unknown kind of reference".into());
                };
                let (Some(Value::Global(kind)), Some(Value::Text(key))) = (id.get(1), id.get(2))
                else {
                    return Err("unknown kind of storage".into());
                };
                let kind = KINDS
                    .iter()
                    .find(|k| kind.strip_prefix("torch ") == Some(k.0))
                    .ok_or_else(|| format!("unknown {kind}"))?
                    .1;
                stack.push(Value::Storage(kind, key.clone()));
            }
            b'R' => {
                let (args, what) = (stack.pop().ok_or(SHORT)?, stack.pop().ok_or(SHORT)?);
                let (Value::Tuple(args), Value::Global(what)) = (args, what) else {
                    return Err("unknown kind of call".into());
                };
                stack.push(match (what.as_str(), &args[..]) {
                    ("collections OrderedDict", []) => Value::dict([]),
                    ("torch._utils _rebuild_parameter", [data, ..]) => data.clone(),
                    ("torch._utils _rebuild_tensor_v2", [Value::Storage(kind, key), Value::Int(offset), Value::Tuple(size), Value::Tuple(stride), ..]) => {
                        if !storages.contains_key(key) {
                            let bytes = read(&format!("data/{key}"))?;
                            let n = bytes.len() / kind.elt_size_in_bytes();
                            storages.insert(key.clone(), Tensor::f_from_data_size(&bytes, &[n as i64], *kind)?);
                        }
                        let ints = |v: &[Value]| v.iter().map(Value::int).collect::<Result<Vec<_>, _>>();
                        storages[key].f_as_strided(ints(size)?, ints(stride)?, *offset)?.into()
                    }
                    _ => return Err(format!("the save file calls {what}, which is not allowed").into()),
                });
            }
            _ => return Err(format!("unknown pickle code {op:#x}").into()),
        }
    }
}
