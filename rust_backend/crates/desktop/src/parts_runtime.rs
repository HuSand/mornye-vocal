//! Takes songs apart on the graphics card or the NPU, through the machine
//! learning runtime of Windows. `windows/parts` wraps it in a library.
use mornye_mobile::{PartsGraph, PartsProcessor, PartsRunner, PartsRuntime};
use std::ffi::{c_char, c_int, c_void};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_APPLICATION_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
    LoadLibraryExW,
};

/// The functions of `windows/parts/parts.h`.
#[derive(Clone, Copy)]
struct Library {
    name: unsafe extern "C" fn(c_int, *mut c_char, c_int) -> c_int,
    open: unsafe extern "C" fn(c_int, *const u16) -> *mut c_void,
    run: unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, *mut f32) -> c_int,
    close: unsafe extern "C" fn(*mut c_void),
}

/// The NPU and the graphics card, by their number in `parts.h`.
const PROCESSORS: std::ops::Range<c_int> = 0..2;

impl Library {
    /// None when the library is not beside the app. It stays loaded.
    fn get() -> Option<Self> {
        static LIBRARY: OnceLock<Option<Library>> = OnceLock::new();
        *LIBRARY.get_or_init(Self::load)
    }

    fn load() -> Option<Self> {
        let name = wide("mornye_parts.dll");
        // SAFETY: the name ends with a zero, and the library is our own.
        let library = unsafe {
            LoadLibraryExW(
                name.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if library.is_null() {
            return None;
        }
        // SAFETY: the names end with a zero, and the types are those of
        // `parts.h`.
        unsafe {
            let find = |name: &std::ffi::CStr| GetProcAddress(library, name.as_ptr().cast());
            Some(Self {
                name: std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    unsafe extern "C" fn(c_int, *mut c_char, c_int) -> c_int,
                >(find(c"mornye_parts_name")?),
                open: std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    unsafe extern "C" fn(c_int, *const u16) -> *mut c_void,
                >(find(c"mornye_parts_open")?),
                run: std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    unsafe extern "C" fn(
                        *mut c_void,
                        *const f32,
                        *const f32,
                        *mut f32,
                        *mut f32,
                    ) -> c_int,
                >(find(c"mornye_parts_run")?),
                close: std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    unsafe extern "C" fn(*mut c_void),
                >(find(c"mornye_parts_close")?),
            })
        }
    }

    fn name(self, processor: c_int) -> Option<String> {
        let mut name = [0u8; 512];
        let size = c_int::try_from(name.len()).ok()?;
        // SAFETY: the library writes at most `size` bytes.
        if unsafe { (self.name)(processor, name.as_mut_ptr().cast(), size) } == 0 {
            return None;
        }
        let name = std::ffi::CStr::from_bytes_until_nul(&name).ok()?;
        Some(name.to_string_lossy().into_owned())
    }
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

/// The machine learning runtime of Windows.
pub(crate) struct WindowsMl;

impl PartsRuntime for WindowsMl {
    fn processors(&self) -> Vec<PartsProcessor> {
        let Some(library) = Library::get() else {
            return Vec::new();
        };
        PROCESSORS
            .filter_map(|processor| library.name(processor))
            .map(|name| PartsProcessor {
                name,
                graph: PartsGraph::Half,
            })
            .collect()
    }

    fn open(&self, processor: PartsProcessor, graph: String) -> Option<Arc<dyn PartsRunner>> {
        let library = Library::get()?;
        let number = PROCESSORS
            .into_iter()
            .find(|number| library.name(*number).as_deref() == Some(processor.name.as_str()))?;
        let graph = wide(&graph);
        // SAFETY: the path ends with a zero.
        let handle = unsafe { (library.open)(number, graph.as_ptr()) };
        if handle.is_null() {
            return None;
        }
        Some(Arc::new(Session {
            library,
            handle: Mutex::new(Handle(handle)),
        }))
    }
}

/// The session of the library. Null once it is closed.
struct Handle(*mut c_void);

// SAFETY: the library may be called from every thread, one at a time.
unsafe impl Send for Handle {}

struct Session {
    library: Library,
    handle: Mutex<Handle>,
}

impl PartsRunner for Session {
    fn run(&self, spectrum: u64, sound: u64, spectrum_out: u64, sound_out: u64) -> bool {
        fn at<T>(address: u64) -> *mut T {
            std::ptr::with_exposed_provenance_mut(usize::try_from(address).unwrap_or_default())
        }
        let handle = self.handle.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: the addresses are valid during this call, with the sizes
        // of [PartsRunner::run], and the lock keeps the session open.
        let ran = unsafe {
            (self.library.run)(
                handle.0,
                at(spectrum),
                at(sound),
                at(spectrum_out),
                at(sound_out),
            )
        };
        ran != 0
    }

    fn finish(&self) {
        let mut handle = self.handle.lock().unwrap_or_else(PoisonError::into_inner);
        let handle = std::mem::replace(&mut handle.0, std::ptr::null_mut());
        // SAFETY: the handle is used only once here; null is allowed.
        unsafe { (self.library.close)(handle) };
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.finish();
    }
}
