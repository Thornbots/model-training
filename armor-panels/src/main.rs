//! Armor panels in real size. The mouse, scrolling and pinching do nothing, so the size can't change by accident.
mod draw;
mod label;
mod panels;
mod screen;
mod size;

use draw::{Art, Picture};
use panels::Move;
use sdl2::{
    event::Event,
    keyboard::{Keycode as K, Mod},
    pixels::Color,
    pixels::PixelFormatEnum,
    rect::Rect,
    surface::Surface,
    video::FullscreenType as F,
};
use size::Size;
use std::{
    error::Error,
    path::PathBuf,
    time::{Duration, Instant},
};

const USAGE: &str = "armor-panels [--px-per-mm NUMBER] [--decals FOLDER] [--save FOLDER]

--px-per-mm  pixels per mm of the screen, if its own size is wrong or unknown
--decals     the stickers' pictures (install.sh fetches them)
--save       write all panels as PNG files instead of showing them; needs --px-per-mm

Keys: Left and Right: number. C or Space: color. S: dot matrix or sticker. H: real, half or quarter size (Shift+H: back). F: full screen. Q or Esc: quit.";

const LABEL_TIME: Duration = Duration::from_secs(2);

struct Args {
    px_per_mm: Option<f64>,
    decals: PathBuf,
    save: Option<PathBuf>,
}

impl Args {
    fn read(mut from: impl Iterator<Item = String>) -> Result<Self, Box<dyn Error>> {
        let data = std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| Some(PathBuf::from(std::env::var_os("HOME")?).join(".local/share")));
        let mut args = Self {
            px_per_mm: None,
            decals: data.unwrap_or_default().join("armor-panels/decals"),
            save: None,
        };
        while let Some(name) = from.next() {
            let mut value = || from.next().ok_or(format!("{name} needs a value"));
            match name.as_str() {
                "--px-per-mm" => {
                    args.px_per_mm = Some(
                        value()?
                            .parse()
                            .ok()
                            .filter(|k| (0.5..100.0).contains(k))
                            .ok_or("--px-per-mm: a number like 5.58")?,
                    )
                }
                "--decals" => args.decals = value()?.into(),
                "--save" => args.save = Some(value()?.into()),
                _ => return Err(USAGE.into()),
            }
        }
        Ok(args)
    }
}

fn save(art: &Art, to: &std::path::Path, px_per_mm: f64) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(to)?;
    for panel in panels::all() {
        let p = art.draw(panel, px_per_mm);
        let file = std::fs::File::create(to.join(panel.name() + ".png"))?;
        let mut png = png::Encoder::new(file, p.width as u32, p.height as u32);
        png.set_color(png::ColorType::Rgb);
        png.write_header()?.write_image_data(&p.rgb)?;
    }
    Ok(())
}

fn show(art: &Art, fixed: Option<f64>) -> Result<(), Box<dyn Error>> {
    // Otherwise some desktops give a Wayland session an X11 window, which they may scale.
    if std::env::var_os("WAYLAND_DISPLAY").is_some() && std::env::var_os("SDL_VIDEODRIVER").is_none() {
        sdl2::hint::set("SDL_VIDEODRIVER", "wayland,x11");
    }
    sdl2::hint::set("SDL_APP_ID", "armor-panels");
    let sdl = sdl2::init()?;
    let video = sdl.video()?;
    video.disable_screen_saver();
    let mut window = video
        .window("Armor Panels", 1280, 800)
        .fullscreen_desktop()
        .allow_highdpi()
        .resizable()
        .build()?;
    let mode = video.desktop_display_mode(window.display_index()?)?;
    let found = screen::find((mode.w as u32, mode.h as u32));
    if fixed.is_none() && found.is_none() {
        return Err(
            "this screen doesn't say how big it is, or there are several: give --px-per-mm, its width in pixels divided by its width in mm"
                .into(),
        );
    }
    sdl.mouse().show_cursor(false);
    let mut events = sdl.event_pump()?;
    let all = panels::all();
    let (mut at, mut size, mut px_per_mm) = (0, Size::Real, 0.0);
    let mut label_until: Option<Instant> = None;
    let mut drawn: Option<((usize, Size, f64), Picture)> = None;
    loop {
        let mut target = window.surface(&events)?;
        let (w, h) = target.size();
        // Only a full screen's width can be compared with the mm. A smaller window keeps the last value.
        if let Some(k) = fixed {
            px_per_mm = k;
        } else if let Some(s) = found.filter(|_| px_per_mm == 0.0 || is_full(window.fullscreen_state())) {
            px_per_mm = s.px_per_mm(w);
        }
        let want = (at, size, px_per_mm);
        if drawn.as_ref().is_none_or(|d| d.0 != want) {
            drawn = Some((want, art.draw(all[at], px_per_mm / size.times_farther())));
        }
        let picture = &mut drawn.as_mut().expect("drawn above").1;
        let (pw, ph) = (picture.width as u32, picture.height as u32);
        target.fill_rect(None, Color::BLACK)?;
        let to = Rect::new((w as i32 - pw as i32) / 2, (h as i32 - ph as i32) / 2, pw, ph);
        Surface::from_data(&mut picture.rgb, pw, ph, pw * 3, PixelFormatEnum::RGB24)?.blit(None, &mut target, to)?;
        let left = label_until
            .map(|t| t.saturating_duration_since(Instant::now()))
            .filter(|t| !t.is_zero());
        if left.is_some() {
            for (x, y, side) in label::squares(size.label()) {
                target.fill_rect(Rect::new(x, y, side, side), Color::GRAY)?;
            }
        }
        target.finish()?;
        let event = match left {
            // A millisecond more, so that the label's time is over when we draw again.
            Some(t) => events.wait_event_timeout(t.as_millis() as u32 + 1),
            None => Some(events.wait_event()),
        };
        let Some(event) = event else { continue };
        let step = match event {
            Event::Quit { .. } => return Ok(()),
            Event::KeyDown {
                keycode: Some(key),
                keymod,
                repeat: false,
                ..
            } => match key {
                K::Q | K::Escape => return Ok(()),
                K::C | K::Space => Move::Color,
                K::Right => Move::Next,
                K::Left => Move::Previous,
                K::S => Move::Kind,
                K::H => {
                    size = if keymod.intersects(Mod::LSHIFTMOD | Mod::RSHIFTMOD) {
                        size.larger()
                    } else {
                        size.smaller()
                    };
                    label_until = Some(Instant::now() + LABEL_TIME);
                    continue;
                }
                K::F => {
                    window.set_fullscreen(if is_full(window.fullscreen_state()) { F::Off } else { F::Desktop })?;
                    continue;
                }
                _ => continue,
            },
            _ => continue,
        };
        at = panels::go(&all, at, step);
    }
}

fn is_full(state: F) -> bool {
    state != F::Off
}

fn main() -> Result<(), Box<dyn Error>> {
    let run = || {
        let args = Args::read(std::env::args().skip(1))?;
        let art = Art::load(&args.decals)?;
        match (&args.save, args.px_per_mm) {
            (Some(to), Some(k)) => save(&art, to, k),
            (Some(_), None) => Err("--save needs --px-per-mm".into()),
            (None, k) => show(&art, k),
        }
    };
    run().map_err(|e: Box<dyn Error>| {
        eprintln!("{e}");
        std::process::exit(1)
    })
}
