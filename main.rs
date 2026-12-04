use std::alloc::{self, Layout};
use std::cell::UnsafeCell;
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::{mem, ptr};

// ------------------------------------------------------------
// NonNull
// ------------------------------------------------------------

struct NonNull<T> {
    ptr: *mut T,
}

impl<T> Copy for NonNull<T> {}

impl<T> Clone for NonNull<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> NonNull<T> {
    fn new(ptr: *mut T) -> Option<Self> {
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr })
        }
    }

    fn dangling() -> Self {
        Self {
            ptr: mem::align_of::<T>() as *mut T,
        }
    }

    fn as_ptr(&self) -> *mut T {
        self.ptr
    }

    /// # Safety
    ///
    /// The pointer must be valid for reads and properly aligned.
    unsafe fn as_ref(&self) -> &T {
        unsafe {
            self.ptr.as_ref().expect("NonNull guarantees Some(ptr)")
        }
    }

    /// # Safety
    ///
    /// The pointer must be valid for exclusive access and properly aligned.
    unsafe fn as_mut(&mut self) -> &mut T {
        unsafe {
            self.ptr.as_mut().expect("NonNull guarantees Some(ptr)")
        }
    }
}

// ------------------------------------------------------------
// Box
// ------------------------------------------------------------

struct Box<T> {
    ptr: NonNull<T>,
    owned: bool,
}

impl<T> Deref for Box<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        unsafe { self.ptr.as_ref() }
    }
}

impl<T> DerefMut for Box<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        unsafe { self.ptr.as_mut() }
    }
}

impl<T> Drop for Box<T> {
    fn drop(&mut self) {
        if !self.owned {
            return;
        }

        unsafe {
            ptr::drop_in_place(self.ptr.as_ptr());
        }

        let layout = Layout::new::<T>();

        if layout.size() != 0 {
            unsafe {
                alloc::dealloc(self.ptr.as_ptr().cast(), layout);
            }
        }
    }
}

impl<T> Box<T> {
    fn new(value: T) -> Self {
        let layout = Layout::new::<T>();

        let ptr = if layout.size() == 0 {
            NonNull::dangling()
        } else {
            let raw = unsafe {
                alloc::alloc(layout).cast::<T>()
            };

            match NonNull::new(raw) {
                Some(ptr) => ptr,
                None => alloc::handle_alloc_error(layout),
            }
        };

        unsafe {
            ptr.as_ptr().write(value);
        }

        Self {
            ptr,
            owned: true,
        }
    }

    /// # Safety
    ///
    /// `ptr` must be a non-null pointer to a valid, initialized `T`,
    /// allocated using the global allocator with the correct layout.
    ///
    /// The caller must ensure that no other owner will drop or
    /// deallocate this allocation.
    unsafe fn from_raw(ptr: *mut T) -> Self {
        Self {
            ptr: NonNull::new(ptr).expect("Box::from_raw received null"),
            owned: true,
        }
    }

    fn into_inner(self) -> T {
        let this = ManuallyDrop::new(self);

        let value = unsafe {
            this.ptr.as_ptr().read()
        };

        let layout = Layout::new::<T>();

        if layout.size() != 0 {
            unsafe {
                alloc::dealloc(this.ptr.as_ptr().cast(), layout);
            }
        }

        value
    }

    fn leak(mut self) -> NonNull<T> {
        self.owned = false;
        self.ptr
    }
}

// ------------------------------------------------------------
// Cell
// ------------------------------------------------------------

struct Cell<T> {
    inner: UnsafeCell<T>,
}

impl<T> Cell<T> {
    fn new(value: T) -> Self {
        Self {
            inner: UnsafeCell::new(value),
        }
    }

    fn into_inner(self) -> T {
        self.inner.into_inner()
    }

    fn as_ptr(&self) -> *mut T {
        self.inner.get()
    }

    fn replace(&self, value: T) -> T {
        unsafe {
            ptr::replace(self.inner.get(), value)
        }
    }

    fn set(&self, value: T) {
        drop(self.replace(value));
    }

    fn get(&self) -> T
    where
        T: Copy,
    {
        unsafe {
            *self.inner.get()
        }
    }

    fn take(&self) -> T
    where
        T: Default,
    {
        self.replace(T::default())
    }
}

// ------------------------------------------------------------
// RefCell
// ------------------------------------------------------------

struct RefCell<T> {
    inner: Cell<T>,
    borrow_const: Cell<usize>,
    borrow_mut: Cell<bool>,
}

struct Ref<'a, T> {
    cell: &'a RefCell<T>,
}

struct RefMut<'a, T> {
    cell: &'a RefCell<T>,
}

impl<T> RefCell<T> {
    fn new(value: T) -> Self {
        Self {
            inner: Cell::new(value),
            borrow_const: Cell::new(0),
            borrow_mut: Cell::new(false),
        }
    }

    fn into_inner(self) -> T {
        self.inner.into_inner()
    }

    /// # Safety
    ///
    /// The returned reference must not outlive the RefCell.
    ///
    /// No mutable borrow may occur while the returned reference
    /// is alive.
    unsafe fn try_borrow_unguarded(&self) -> Option<&T> {
        if self.borrow_mut.get() {
            None
        } else {
            Some(unsafe { &*self.inner.as_ptr() })
        }
    }

    fn get_mut(&mut self) -> &mut T {
        unsafe {
            &mut *self.inner.as_ptr()
        }
    }

    fn borrow(&self) -> Ref<'_, T> {
        let count = self.borrow_const.get();

        if self.borrow_mut.get() {
            panic!("RefCell already mutably borrowed");
        }

        if count == usize::MAX {
            panic!("RefCell borrow count limit reached");
        }

        self.borrow_const.set(count + 1);

        Ref { cell: self }
    }

    fn borrow_mut(&self) -> RefMut<'_, T> {
        if self.borrow_mut.get() {
            panic!("RefCell already mutably borrowed");
        }

        if self.borrow_const.get() != 0 {
            panic!("RefCell already borrowed");
        }

        self.borrow_mut.set(true);

        RefMut { cell: self }
    }
}

impl<T> Deref for Ref<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        unsafe {
            &*self.cell.inner.as_ptr()
        }
    }
}

impl<T> Drop for Ref<'_, T> {
    fn drop(&mut self) {
        self.cell.borrow_const.set(
            self.cell.borrow_const.get() - 1
        );
    }
}

impl<T> Deref for RefMut<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        unsafe {
            &*self.cell.inner.as_ptr()
        }
    }
}

impl<T> DerefMut for RefMut<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        unsafe {
            &mut *self.cell.inner.as_ptr()
        }
    }
}

impl<T> Drop for RefMut<'_, T> {
    fn drop(&mut self) {
        self.cell.borrow_mut.set(false);
    }
}

// ------------------------------------------------------------
// Rc / Weak
// ------------------------------------------------------------

struct RcInner<T> {
    strong: Cell<usize>,
    weak: Cell<usize>,
    inner: T,
}

struct Rc<T> {
    ptr: NonNull<RcInner<T>>,
}

struct Weak<T> {
    ptr: NonNull<RcInner<T>>,
}

impl<T> Rc<T> {
    fn new(value: T) -> Self {
        let boxed = Box::new(RcInner {
            strong: Cell::new(1),

            // One implicit weak reference keeps the allocation
            // alive while strong references exist.
            weak: Cell::new(1),

            inner: value,
        });

        Self {
            ptr: boxed.leak(),
        }
    }

    fn inner(&self) -> &RcInner<T> {
        unsafe {
            self.ptr.as_ref()
        }
    }

    fn strong_count(this: &Self) -> usize {
        this.inner().strong.get()
    }

    fn weak_count(this: &Self) -> usize {
        let inner = this.inner();

        let weak = inner.weak.get();

        if inner.strong.get() == 0 {
            weak
        } else {
            weak - 1
        }
    }

    fn downgrade(this: &Self) -> Weak<T> {
        let weak = this.inner().weak.get();

        let weak = weak
            .checked_add(1)
            .expect("Rc weak count overflow");

        this.inner().weak.set(weak);

        Weak {
            ptr: this.ptr,
        }
    }
}

impl<T> Deref for Rc<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.inner().inner
    }
}

impl<T> Clone for Rc<T> {
    fn clone(&self) -> Self {
        let strong = self.inner().strong.get();

        let strong = strong
            .checked_add(1)
            .expect("Rc strong count overflow");

        self.inner().strong.set(strong);

        Self {
            ptr: self.ptr,
        }
    }
}

impl<T> Drop for Rc<T> {
    fn drop(&mut self) {
        let raw = self.ptr.as_ptr();

        unsafe {
            let strong = (*raw).strong.get() - 1;
            (*raw).strong.set(strong);

            if strong != 0 {
                return;
            }

            // The implicit weak reference is released by this guard's
            // Drop, after the value is dropped, even if T::drop panics.
            let _release = Weak { ptr: self.ptr };

            // The last strong reference is gone. Drop the contained
            // value through a raw pointer (no live shared reference
            // to the whole RcInner exists here).
            ptr::drop_in_place(&raw mut (*raw).inner);
        }
    }
}

impl<T> Weak<T> {
    // Only touch the counter fields; the `inner` value may
    // already have been dropped.
    fn strong(&self) -> &Cell<usize> {
        unsafe { &(*self.ptr.as_ptr()).strong }
    }

    fn weak(&self) -> &Cell<usize> {
        unsafe { &(*self.ptr.as_ptr()).weak }
    }

    fn upgrade(&self) -> Option<Rc<T>> {
        let strong = self.strong().get();

        if strong == 0 {
            return None;
        }

        let strong = strong
            .checked_add(1)
            .expect("Rc strong count overflow");

        self.strong().set(strong);

        Some(Rc {
            ptr: self.ptr,
        })
    }
}

impl<T> Clone for Weak<T> {
    fn clone(&self) -> Self {
        let weak = self.weak().get();

        let weak = weak
            .checked_add(1)
            .expect("Rc weak count overflow");

        self.weak().set(weak);

        Self {
            ptr: self.ptr,
        }
    }
}

impl<T> Drop for Weak<T> {
    fn drop(&mut self) {
        let weak = self.weak().get() - 1;

        self.weak().set(weak);

        // Only free the allocation if no strong references
        // or weak references remain.
        if weak == 0 {
            unsafe {
                alloc::dealloc(
                    self.ptr.as_ptr().cast(),
                    Layout::new::<RcInner<T>>(),
                );
            }
        }
    }
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

use std::panic::{catch_unwind, AssertUnwindSafe};

fn check(name: &str, should_panic: bool, test: impl FnOnce()) {
    let panicked = catch_unwind(AssertUnwindSafe(test)).is_err();

    if panicked == should_panic {
        println!("PASS: {name}");
    } else if should_panic {
        println!("FAIL: {name} (expected a panic, but it returned normally)");
    } else {
        println!("FAIL: {name} (panicked unexpectedly)");
    }
}

fn main() {
    // Box
    check("Box stores and dereferences a value", false, || {
        let value = Box::new(42);
        assert_eq!(*value, 42);
    });

    check("Box can hold a non-Copy value", false, || {
        let value = Box::new(String::from("hello"));
        assert_eq!(value.as_str(), "hello");
    });

    // Cell
    check("Cell get and set", false, || {
        let cell = Cell::new(10);
        assert_eq!(cell.get(), 10);
        cell.set(20);
        assert_eq!(cell.get(), 20);
    });

    check("Cell replaces its value", false, || {
        let cell = Cell::new(10);
        let old = cell.replace(30);
        assert_eq!(old, 10);
        assert_eq!(cell.get(), 30);
    });

    // RefCell
    check("RefCell allows an immutable borrow", false, || {
        let cell = RefCell::new(10);
        assert_eq!(*cell.borrow(), 10);
    });

    check("RefCell allows multiple immutable borrows", false, || {
        let cell = RefCell::new(10);
        let first = cell.borrow();
        let second = cell.borrow();

        assert_eq!(*first, 10);
        assert_eq!(*second, 10);
    });

    check("RefCell allows a mutable borrow", false, || {
        let cell = RefCell::new(10);
        *cell.borrow_mut() = 20;
        assert_eq!(*cell.borrow(), 20);
    });

    check("RefCell rejects mutable borrow while immutably borrowed", true, || {
        let cell = RefCell::new(10);
        let _read = cell.borrow();
        let _write = cell.borrow_mut();
    });

    check("RefCell rejects two simultaneous mutable borrows", true, || {
        let cell = RefCell::new(10);
        let _first = cell.borrow_mut();
        let _second = cell.borrow_mut();
    });

    check("RefCell allows mutable borrow after immutable borrow is dropped", false, || {
        let cell = RefCell::new(10);

        {
            let _read = cell.borrow();
        }

        *cell.borrow_mut() = 20;
        assert_eq!(*cell.borrow(), 20);
    });

    // Rc
    check("Rc starts with one strong reference", false, || {
        let value = Rc::new(42);
        assert_eq!(Rc::strong_count(&value), 1);
    });

    check("Rc clone increments strong count", false, || {
        let first = Rc::new(42);
        let second = Rc::clone(&first);

        assert_eq!(Rc::strong_count(&first), 2);
        assert_eq!(*first, 42);
        assert_eq!(*second, 42);
    });

    check("Dropping an Rc clone decrements strong count", false, || {
        let first = Rc::new(42);
        {
            let _second = Rc::clone(&first);
            assert_eq!(Rc::strong_count(&first), 2);
        }

        assert_eq!(Rc::strong_count(&first), 1);
    });

    // Weak
    check("Weak upgrades while a strong reference exists", false, || {
        let value = Rc::new(42);
        let weak = Rc::downgrade(&value);

        assert_eq!(*weak.upgrade().expect("upgrade should succeed"), 42);
    });

    check("Weak fails to upgrade after last Rc is dropped", false, || {
        let weak = {
            let value = Rc::new(42);
            Rc::downgrade(&value)
        };

        assert!(weak.upgrade().is_none());
    });

    check("Weak does not keep the value alive", false, || {
        let weak = {
            let value = Rc::new(42);
            let weak = Rc::downgrade(&value);
            assert_eq!(Rc::strong_count(&value), 1);
            weak
        };

        assert!(weak.upgrade().is_none());
    });
}
