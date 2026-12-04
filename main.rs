#![allow(dead_code)]

use std::alloc::{self, GlobalAlloc, Layout, System};
use std::cell::UnsafeCell;
use std::cmp::Ordering;
use std::fmt;
use std::future::Future;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::mem::{self, ManuallyDrop, MaybeUninit};
use std::ops::{Deref, DerefMut};
use std::pin::Pin;
use std::ptr;
use std::task::{Context, Poll};

// ------------------------------------------------------------
// NonNull
// ------------------------------------------------------------

// Stores `*const T` so that NonNull<T> (and everything built on it)
// is covariant in T, like the real one.
struct NonNull<T: ?Sized> {
    ptr: *const T,
}

impl<T: ?Sized> Copy for NonNull<T> {}

impl<T: ?Sized> Clone for NonNull<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: ?Sized> NonNull<T> {
    fn new(ptr: *mut T) -> Option<Self> {
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr: ptr as *const T })
        }
    }

    /// # Safety
    ///
    /// `ptr` must not be null.
    unsafe fn new_unchecked(ptr: *mut T) -> Self {
        Self { ptr: ptr as *const T }
    }

    fn as_ptr(&self) -> *mut T {
        self.ptr as *mut T
    }

    fn cast<U>(self) -> NonNull<U> {
        NonNull {
            ptr: self.ptr.cast::<U>(),
        }
    }

    /// # Safety
    ///
    /// The pointer must be valid for reads and properly aligned.
    unsafe fn as_ref(&self) -> &T {
        unsafe { &*self.ptr }
    }

    /// # Safety
    ///
    /// The pointer must be valid for exclusive access and properly aligned.
    unsafe fn as_mut(&mut self) -> &mut T {
        unsafe { &mut *self.as_ptr() }
    }
}

impl<T> NonNull<T> {
    fn dangling() -> Self {
        Self {
            ptr: mem::align_of::<T>() as *const T,
        }
    }
}

impl<T: ?Sized> PartialEq for NonNull<T> {
    fn eq(&self, other: &Self) -> bool {
        ptr::eq(self.ptr, other.ptr)
    }
}

impl<T: ?Sized> Eq for NonNull<T> {}

impl<T: ?Sized> fmt::Debug for NonNull<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Pointer::fmt(&self.ptr, f)
    }
}

impl<T: ?Sized> fmt::Pointer for NonNull<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Pointer::fmt(&self.ptr, f)
    }
}

impl<T: ?Sized> From<&T> for NonNull<T> {
    fn from(r: &T) -> Self {
        Self { ptr: r }
    }
}

impl<T: ?Sized> From<&mut T> for NonNull<T> {
    fn from(r: &mut T) -> Self {
        Self { ptr: r as *const T }
    }
}

// ------------------------------------------------------------
// Box
// ------------------------------------------------------------

struct Box<T> {
    ptr: NonNull<T>,
    owned: bool,
}

unsafe impl<T: Send> Send for Box<T> {}
unsafe impl<T: Sync> Sync for Box<T> {}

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
            let raw = unsafe { alloc::alloc(layout).cast::<T>() };

            match NonNull::new(raw) {
                Some(ptr) => ptr,
                None => alloc::handle_alloc_error(layout),
            }
        };

        unsafe {
            ptr.as_ptr().write(value);
        }

        Self { ptr, owned: true }
    }

    fn new_uninit() -> Box<MaybeUninit<T>> {
        Box::new(MaybeUninit::uninit())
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

        let value = unsafe { this.ptr.as_ptr().read() };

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

    // The functions below are associated functions (called as
    // `Box::into_raw(b)`) so they never shadow methods of `T`
    // through auto-deref.

    fn into_raw(mut b: Self) -> *mut T {
        b.owned = false;
        b.ptr.as_ptr()
    }

    fn leak_mut<'a>(b: Self) -> &'a mut T
    where
        T: 'a,
    {
        unsafe { &mut *Box::into_raw(b) }
    }

    fn as_ptr(b: &Self) -> *const T {
        b.ptr.as_ptr()
    }

    fn as_mut_ptr(b: &mut Self) -> *mut T {
        b.ptr.as_ptr()
    }
}

impl<T> Box<MaybeUninit<T>> {
    /// # Safety
    ///
    /// The value must have been fully initialized.
    unsafe fn assume_init(b: Self) -> Box<T> {
        let b = ManuallyDrop::new(b);

        Box {
            ptr: b.ptr.cast::<T>(),
            owned: b.owned,
        }
    }

    fn write(mut b: Self, value: T) -> Box<T> {
        (*b).write(value);
        unsafe { Box::assume_init(b) }
    }
}

impl<T: Clone> Clone for Box<T> {
    fn clone(&self) -> Self {
        Box::new((**self).clone())
    }
}

impl<T: Default> Default for Box<T> {
    fn default() -> Self {
        Box::new(T::default())
    }
}

impl<T> From<T> for Box<T> {
    fn from(value: T) -> Self {
        Box::new(value)
    }
}

impl<T: fmt::Debug> fmt::Debug for Box<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl<T: fmt::Display> fmt::Display for Box<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&**self, f)
    }
}

impl<T> fmt::Pointer for Box<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Pointer::fmt(&self.ptr, f)
    }
}

impl<T: PartialEq> PartialEq for Box<T> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Eq> Eq for Box<T> {}

impl<T: PartialOrd> PartialOrd for Box<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (**self).partial_cmp(&**other)
    }
}

impl<T: Ord> Ord for Box<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        (**self).cmp(&**other)
    }
}

impl<T: Hash> Hash for Box<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (**self).hash(state);
    }
}

impl<T> AsRef<T> for Box<T> {
    fn as_ref(&self) -> &T {
        self
    }
}

impl<T> AsMut<T> for Box<T> {
    fn as_mut(&mut self) -> &mut T {
        self
    }
}

impl<T> std::borrow::Borrow<T> for Box<T> {
    fn borrow(&self) -> &T {
        self
    }
}

impl<I: Iterator> Iterator for Box<I> {
    type Item = I::Item;

    fn next(&mut self) -> Option<I::Item> {
        (**self).next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (**self).size_hint()
    }
}

impl<I: DoubleEndedIterator> DoubleEndedIterator for Box<I> {
    fn next_back(&mut self) -> Option<I::Item> {
        (**self).next_back()
    }
}

impl<I: ExactSizeIterator> ExactSizeIterator for Box<I> {}

impl<F: Future + Unpin> Future for Box<F> {
    type Output = F::Output;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<F::Output> {
        Pin::new(&mut **self).poll(cx)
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

    fn get_mut(&mut self) -> &mut T {
        self.inner.get_mut()
    }

    fn replace(&self, value: T) -> T {
        unsafe { ptr::replace(self.inner.get(), value) }
    }

    fn set(&self, value: T) {
        drop(self.replace(value));
    }

    fn swap(&self, other: &Self) {
        if ptr::eq(self, other) {
            return;
        }

        unsafe {
            ptr::swap(self.inner.get(), other.inner.get());
        }
    }

    fn get(&self) -> T
    where
        T: Copy,
    {
        unsafe { *self.inner.get() }
    }

    fn update(&self, f: impl FnOnce(T) -> T)
    where
        T: Copy,
    {
        self.set(f(self.get()));
    }

    fn take(&self) -> T
    where
        T: Default,
    {
        self.replace(T::default())
    }
}

impl<T: Default> Default for Cell<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: Copy> Clone for Cell<T> {
    fn clone(&self) -> Self {
        Self::new(self.get())
    }
}

impl<T> From<T> for Cell<T> {
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl<T: Copy + fmt::Debug> fmt::Debug for Cell<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cell").field("value", &self.get()).finish()
    }
}

impl<T: Copy + PartialEq> PartialEq for Cell<T> {
    fn eq(&self, other: &Self) -> bool {
        self.get() == other.get()
    }
}

impl<T: Copy + Eq> Eq for Cell<T> {}

impl<T: Copy + PartialOrd> PartialOrd for Cell<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.get().partial_cmp(&other.get())
    }
}

impl<T: Copy + Ord> Ord for Cell<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.get().cmp(&other.get())
    }
}

// ------------------------------------------------------------
// RefCell
// ------------------------------------------------------------

// `borrow` > 0: that many shared borrows.
// `borrow` < 0: that many (negated) exclusive borrows. More than one
// only happens through `RefMut::map_split`.
struct RefCell<T> {
    inner: Cell<T>,
    borrow: Cell<isize>,
}

struct Ref<'a, T: ?Sized> {
    value: NonNull<T>,
    borrow: &'a Cell<isize>,
}

struct RefMut<'a, T: ?Sized> {
    value: NonNull<T>,
    borrow: &'a Cell<isize>,
    _marker: PhantomData<&'a mut T>,
}

#[derive(Debug)]
struct BorrowError;

#[derive(Debug)]
struct BorrowMutError;

impl fmt::Display for BorrowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("already mutably borrowed")
    }
}

impl fmt::Display for BorrowMutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("already borrowed")
    }
}

impl std::error::Error for BorrowError {}
impl std::error::Error for BorrowMutError {}

impl<T> RefCell<T> {
    fn new(value: T) -> Self {
        Self {
            inner: Cell::new(value),
            borrow: Cell::new(0),
        }
    }

    fn into_inner(self) -> T {
        self.inner.into_inner()
    }

    fn as_ptr(&self) -> *mut T {
        self.inner.as_ptr()
    }

    fn get_mut(&mut self) -> &mut T {
        self.inner.get_mut()
    }

    /// # Safety
    ///
    /// The returned reference must not outlive the RefCell.
    ///
    /// No mutable borrow may occur while the returned reference
    /// is alive.
    unsafe fn try_borrow_unguarded(&self) -> Option<&T> {
        if self.borrow.get() < 0 {
            None
        } else {
            Some(unsafe { &*self.inner.as_ptr() })
        }
    }

    fn try_borrow(&self) -> Result<Ref<'_, T>, BorrowError> {
        let count = self.borrow.get();

        if count < 0 {
            return Err(BorrowError);
        }

        let count = count.checked_add(1).ok_or(BorrowError)?;
        self.borrow.set(count);

        Ok(Ref {
            value: unsafe { NonNull::new_unchecked(self.inner.as_ptr()) },
            borrow: &self.borrow,
        })
    }

    fn try_borrow_mut(&self) -> Result<RefMut<'_, T>, BorrowMutError> {
        if self.borrow.get() != 0 {
            return Err(BorrowMutError);
        }

        self.borrow.set(-1);

        Ok(RefMut {
            value: unsafe { NonNull::new_unchecked(self.inner.as_ptr()) },
            borrow: &self.borrow,
            _marker: PhantomData,
        })
    }

    fn borrow(&self) -> Ref<'_, T> {
        match self.try_borrow() {
            Ok(r) => r,
            Err(_) => panic!("RefCell already mutably borrowed"),
        }
    }

    fn borrow_mut(&self) -> RefMut<'_, T> {
        match self.try_borrow_mut() {
            Ok(r) => r,
            Err(_) => panic!("RefCell already borrowed"),
        }
    }

    fn replace(&self, value: T) -> T {
        mem::replace(&mut *self.borrow_mut(), value)
    }

    fn replace_with(&self, f: impl FnOnce(&mut T) -> T) -> T {
        let mut guard = self.borrow_mut();
        let new = f(&mut *guard);
        mem::replace(&mut *guard, new)
    }

    fn swap(&self, other: &Self) {
        mem::swap(&mut *self.borrow_mut(), &mut *other.borrow_mut());
    }

    fn take(&self) -> T
    where
        T: Default,
    {
        self.replace(T::default())
    }
}

impl<T: Default> Default for RefCell<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: Clone> Clone for RefCell<T> {
    fn clone(&self) -> Self {
        Self::new(self.borrow().clone())
    }
}

impl<T> From<T> for RefCell<T> {
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl<T: fmt::Debug> fmt::Debug for RefCell<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut d = f.debug_struct("RefCell");

        match self.try_borrow() {
            Ok(guard) => d.field("value", &&*guard),
            Err(_) => d.field("value", &format_args!("<borrowed>")),
        };

        d.finish()
    }
}

impl<T: PartialEq> PartialEq for RefCell<T> {
    fn eq(&self, other: &Self) -> bool {
        *self.borrow() == *other.borrow()
    }
}

impl<T: Eq> Eq for RefCell<T> {}

impl<T: PartialOrd> PartialOrd for RefCell<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (*self.borrow()).partial_cmp(&*other.borrow())
    }
}

impl<T: Ord> Ord for RefCell<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        (*self.borrow()).cmp(&*other.borrow())
    }
}

// ---- Ref ----

impl<'a, T: ?Sized> Ref<'a, T> {
    #[allow(clippy::should_implement_trait)]
    fn clone(orig: &Ref<'a, T>) -> Ref<'a, T> {
        let count = orig
            .borrow
            .get()
            .checked_add(1)
            .expect("RefCell borrow count limit reached");

        orig.borrow.set(count);

        Ref {
            value: orig.value,
            borrow: orig.borrow,
        }
    }

    fn map<U: ?Sized, F>(orig: Ref<'a, T>, f: F) -> Ref<'a, U>
    where
        F: FnOnce(&T) -> &U,
    {
        // If `f` panics, `orig` is dropped normally and releases its borrow.
        let value = NonNull::from(f(&*orig));
        let borrow = orig.borrow;
        mem::forget(orig);

        Ref { value, borrow }
    }

    fn filter_map<U: ?Sized, F>(orig: Ref<'a, T>, f: F) -> Result<Ref<'a, U>, Ref<'a, T>>
    where
        F: FnOnce(&T) -> Option<&U>,
    {
        match f(&*orig).map(NonNull::from) {
            Some(value) => {
                let borrow = orig.borrow;
                mem::forget(orig);

                Ok(Ref { value, borrow })
            }
            None => Err(orig),
        }
    }

    fn map_split<U: ?Sized, V: ?Sized, F>(orig: Ref<'a, T>, f: F) -> (Ref<'a, U>, Ref<'a, V>)
    where
        F: FnOnce(&T) -> (&U, &V),
    {
        let (a, b) = f(&*orig);
        let (a, b) = (NonNull::from(a), NonNull::from(b));

        let borrow = orig.borrow;

        // `orig` counted once; the two halves must count twice.
        borrow.set(
            borrow
                .get()
                .checked_add(1)
                .expect("RefCell borrow count limit reached"),
        );

        mem::forget(orig);

        (Ref { value: a, borrow }, Ref { value: b, borrow })
    }
}

impl<T: ?Sized> Deref for Ref<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        unsafe { &*self.value.as_ptr() }
    }
}

impl<T: ?Sized> Drop for Ref<'_, T> {
    fn drop(&mut self) {
        self.borrow.set(self.borrow.get() - 1);
    }
}

impl<T: ?Sized + fmt::Debug> fmt::Debug for Ref<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl<T: ?Sized + fmt::Display> fmt::Display for Ref<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&**self, f)
    }
}

// ---- RefMut ----

impl<'a, T: ?Sized> RefMut<'a, T> {
    fn map<U: ?Sized, F>(mut orig: RefMut<'a, T>, f: F) -> RefMut<'a, U>
    where
        F: FnOnce(&mut T) -> &mut U,
    {
        let value = NonNull::from(f(&mut *orig));
        let borrow = orig.borrow;
        mem::forget(orig);

        RefMut {
            value,
            borrow,
            _marker: PhantomData,
        }
    }

    fn filter_map<U: ?Sized, F>(
        mut orig: RefMut<'a, T>,
        f: F,
    ) -> Result<RefMut<'a, U>, RefMut<'a, T>>
    where
        F: FnOnce(&mut T) -> Option<&mut U>,
    {
        match f(&mut *orig).map(NonNull::from) {
            Some(value) => {
                let borrow = orig.borrow;
                mem::forget(orig);

                Ok(RefMut {
                    value,
                    borrow,
                    _marker: PhantomData,
                })
            }
            None => Err(orig),
        }
    }

    fn map_split<U: ?Sized, V: ?Sized, F>(
        mut orig: RefMut<'a, T>,
        f: F,
    ) -> (RefMut<'a, U>, RefMut<'a, V>)
    where
        F: FnOnce(&mut T) -> (&mut U, &mut V),
    {
        let (a, b) = f(&mut *orig);
        let (a, b) = (NonNull::from(a), NonNull::from(b));

        let borrow = orig.borrow;

        // `orig` counted -1; the two halves must count -2.
        borrow.set(
            borrow
                .get()
                .checked_sub(1)
                .expect("RefCell borrow count limit reached"),
        );

        mem::forget(orig);

        (
            RefMut {
                value: a,
                borrow,
                _marker: PhantomData,
            },
            RefMut {
                value: b,
                borrow,
                _marker: PhantomData,
            },
        )
    }
}

impl<T: ?Sized> Deref for RefMut<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        unsafe { &*self.value.as_ptr() }
    }
}

impl<T: ?Sized> DerefMut for RefMut<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        unsafe { &mut *self.value.as_ptr() }
    }
}

impl<T: ?Sized> Drop for RefMut<'_, T> {
    fn drop(&mut self) {
        self.borrow.set(self.borrow.get() + 1);
    }
}

impl<T: ?Sized + fmt::Debug> fmt::Debug for RefMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl<T: ?Sized + fmt::Display> fmt::Display for RefMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&**self, f)
    }
}

// ------------------------------------------------------------
// Rc / Weak
// ------------------------------------------------------------

// repr(C) so that RcInner<MaybeUninit<T>> and RcInner<T> share a layout
// (needed by `new_cyclic`) and so `from_raw` can compute the field offset.
#[repr(C)]
struct RcInner<T> {
    strong: Cell<usize>,
    weak: Cell<usize>,
    inner: T,
}

struct Rc<T> {
    ptr: NonNull<RcInner<T>>,
    _marker: PhantomData<RcInner<T>>,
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
            _marker: PhantomData,
        }
    }

    fn new_cyclic(data_fn: impl FnOnce(&Weak<T>) -> T) -> Self {
        // Strong count 0: the value does not exist yet, so upgrades fail.
        let uninit = Box::new(RcInner {
            strong: Cell::new(0),
            weak: Cell::new(1),
            inner: MaybeUninit::<T>::uninit(),
        })
        .leak();

        let ptr: NonNull<RcInner<T>> = uninit.cast();

        // This Weak stands for the implicit weak reference. If `data_fn`
        // panics, dropping it frees the allocation.
        let weak = Weak { ptr };

        let data = data_fn(&weak);

        unsafe {
            ptr::write(&raw mut (*ptr.as_ptr()).inner, data);
            (*ptr.as_ptr()).strong.set(1);
        }

        // The implicit weak reference now belongs to the Rc.
        mem::forget(weak);

        Self {
            ptr,
            _marker: PhantomData,
        }
    }

    fn inner(&self) -> &RcInner<T> {
        unsafe { self.ptr.as_ref() }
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

        let weak = weak.checked_add(1).expect("Rc weak count overflow");

        this.inner().weak.set(weak);

        Weak { ptr: this.ptr }
    }

    fn ptr_eq(this: &Self, other: &Self) -> bool {
        this.ptr == other.ptr
    }

    fn as_ptr(this: &Self) -> *const T {
        unsafe { &raw const (*this.ptr.as_ptr()).inner }
    }

    fn into_raw(this: Self) -> *const T {
        let ptr = Rc::as_ptr(&this);
        mem::forget(this);
        ptr
    }

    /// # Safety
    ///
    /// `ptr` must come from `Rc::into_raw` (of the same `T`), and the
    /// strong count it represents must not have been released already.
    unsafe fn from_raw(ptr: *const T) -> Self {
        let offset = mem::offset_of!(RcInner<T>, inner);

        let inner = unsafe { ptr.cast::<u8>().sub(offset) }
            .cast_mut()
            .cast::<RcInner<T>>();

        Self {
            ptr: unsafe { NonNull::new_unchecked(inner) },
            _marker: PhantomData,
        }
    }

    /// # Safety
    ///
    /// `ptr` must come from `Rc::into_raw`, and the allocation must
    /// still be alive.
    unsafe fn increment_strong_count(ptr: *const T) {
        let rc = ManuallyDrop::new(unsafe { Rc::from_raw(ptr) });
        let _extra = ManuallyDrop::new(Rc::clone(&rc));
    }

    /// # Safety
    ///
    /// `ptr` must come from `Rc::into_raw`, and the strong count must be
    /// at least one.
    unsafe fn decrement_strong_count(ptr: *const T) {
        drop(unsafe { Rc::from_raw(ptr) });
    }

    fn try_unwrap(this: Self) -> Result<T, Self> {
        if Rc::strong_count(&this) != 1 {
            return Err(this);
        }

        let this = ManuallyDrop::new(this);

        unsafe {
            let raw = this.ptr.as_ptr();

            let value = ptr::read(&raw const (*raw).inner);

            // No strong references remain: weak upgrades must fail.
            (*raw).strong.set(0);

            // Release the implicit weak reference (frees if it was the last).
            drop(Weak { ptr: this.ptr });

            Ok(value)
        }
    }

    fn into_inner(this: Self) -> Option<T> {
        Rc::try_unwrap(this).ok()
    }

    fn unwrap_or_clone(this: Self) -> T
    where
        T: Clone,
    {
        Rc::try_unwrap(this).unwrap_or_else(|rc| (*rc).clone())
    }

    fn get_mut(this: &mut Self) -> Option<&mut T> {
        if Rc::strong_count(this) == 1 && Rc::weak_count(this) == 0 {
            Some(unsafe { &mut (*this.ptr.as_ptr()).inner })
        } else {
            None
        }
    }

    fn make_mut(this: &mut Self) -> &mut T
    where
        T: Clone,
    {
        if Rc::strong_count(this) != 1 {
            // Other strong references exist: clone the value.
            *this = Rc::new((**this).clone());
        } else if Rc::weak_count(this) != 0 {
            // Only weak references exist: move the value to a fresh
            // allocation and orphan the old one.
            unsafe {
                let old = this.ptr;
                let value = ptr::read(&raw const (*old.as_ptr()).inner);

                (*old.as_ptr()).strong.set(0);

                let fresh = Rc::new(value);
                ptr::write(this, fresh);

                // Release the old allocation's implicit weak reference.
                drop(Weak { ptr: old });
            }
        }

        unsafe { &mut (*this.ptr.as_ptr()).inner }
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

        let strong = strong.checked_add(1).expect("Rc strong count overflow");

        self.inner().strong.set(strong);

        Self {
            ptr: self.ptr,
            _marker: PhantomData,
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

impl<T: Default> Default for Rc<T> {
    fn default() -> Self {
        Rc::new(T::default())
    }
}

impl<T> From<T> for Rc<T> {
    fn from(value: T) -> Self {
        Rc::new(value)
    }
}

impl<T> From<Box<T>> for Rc<T> {
    fn from(value: Box<T>) -> Self {
        Rc::new(value.into_inner())
    }
}

impl<T: fmt::Debug> fmt::Debug for Rc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl<T: fmt::Display> fmt::Display for Rc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&**self, f)
    }
}

impl<T> fmt::Pointer for Rc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Pointer::fmt(&Rc::as_ptr(self), f)
    }
}

impl<T: PartialEq> PartialEq for Rc<T> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Eq> Eq for Rc<T> {}

impl<T: PartialOrd> PartialOrd for Rc<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (**self).partial_cmp(&**other)
    }
}

impl<T: Ord> Ord for Rc<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        (**self).cmp(&**other)
    }
}

impl<T: Hash> Hash for Rc<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (**self).hash(state);
    }
}

impl<T> AsRef<T> for Rc<T> {
    fn as_ref(&self) -> &T {
        self
    }
}

impl<T> std::borrow::Borrow<T> for Rc<T> {
    fn borrow(&self) -> &T {
        self
    }
}

impl<T> Weak<T> {
    /// A Weak that points to nothing; `upgrade` always returns `None`.
    fn new() -> Self {
        Self {
            ptr: NonNull {
                ptr: usize::MAX as *const RcInner<T>,
            },
        }
    }

    fn is_dangling(&self) -> bool {
        self.ptr.as_ptr() as usize == usize::MAX
    }

    // Only touch the counter fields; the `inner` value may
    // already have been dropped.
    fn counts(&self) -> Option<(&Cell<usize>, &Cell<usize>)> {
        if self.is_dangling() {
            None
        } else {
            let raw = self.ptr.as_ptr();

            Some(unsafe { (&(*raw).strong, &(*raw).weak) })
        }
    }

    fn upgrade(&self) -> Option<Rc<T>> {
        let (strong_cell, _) = self.counts()?;

        let strong = strong_cell.get();

        if strong == 0 {
            return None;
        }

        let strong = strong.checked_add(1).expect("Rc strong count overflow");

        strong_cell.set(strong);

        Some(Rc {
            ptr: self.ptr,
            _marker: PhantomData,
        })
    }

    fn strong_count(&self) -> usize {
        match self.counts() {
            Some((strong, _)) => strong.get(),
            None => 0,
        }
    }

    fn weak_count(&self) -> usize {
        match self.counts() {
            Some((strong, weak)) => {
                if strong.get() > 0 {
                    weak.get() - 1
                } else {
                    0
                }
            }
            None => 0,
        }
    }

    fn ptr_eq(&self, other: &Self) -> bool {
        self.ptr == other.ptr
    }

    fn as_ptr(&self) -> *const T {
        if self.is_dangling() {
            usize::MAX as *const T
        } else {
            unsafe { &raw const (*self.ptr.as_ptr()).inner }
        }
    }

    fn into_raw(self) -> *const T {
        let ptr = self.as_ptr();
        mem::forget(self);
        ptr
    }

    /// # Safety
    ///
    /// `ptr` must come from `Weak::into_raw` (of the same `T`), and the
    /// weak count it represents must not have been released already.
    unsafe fn from_raw(ptr: *const T) -> Self {
        if ptr as usize == usize::MAX {
            return Weak::new();
        }

        let offset = mem::offset_of!(RcInner<T>, inner);

        let inner = unsafe { ptr.cast::<u8>().sub(offset) }
            .cast_mut()
            .cast::<RcInner<T>>();

        Self {
            ptr: unsafe { NonNull::new_unchecked(inner) },
        }
    }
}

impl<T> Default for Weak<T> {
    fn default() -> Self {
        Weak::new()
    }
}

impl<T> fmt::Debug for Weak<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("(Weak)")
    }
}

impl<T> Clone for Weak<T> {
    fn clone(&self) -> Self {
        if let Some((_, weak_cell)) = self.counts() {
            let weak = weak_cell
                .get()
                .checked_add(1)
                .expect("Rc weak count overflow");

            weak_cell.set(weak);
        }

        Self { ptr: self.ptr }
    }
}

impl<T> Drop for Weak<T> {
    fn drop(&mut self) {
        let Some((_, weak_cell)) = self.counts() else {
            return;
        };

        let weak = weak_cell.get() - 1;

        weak_cell.set(weak);

        // Only free the allocation if no strong references
        // or weak references remain.
        if weak == 0 {
            unsafe {
                alloc::dealloc(self.ptr.as_ptr().cast(), Layout::new::<RcInner<T>>());
            }
        }
    }
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

use std::collections::hash_map::DefaultHasher;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering as AtomicOrdering};

// Counts live heap allocations so every non-panicking test also
// proves that it freed everything it allocated.
struct CountingAlloc;

static LIVE: AtomicIsize = AtomicIsize::new(0);
static FAILED: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };

        if !ptr.is_null() {
            LIVE.fetch_add(1, AtomicOrdering::Relaxed);
        }

        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(1, AtomicOrdering::Relaxed);

        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn check(name: &str, should_panic: bool, test: impl FnOnce()) {
    let before = LIVE.load(AtomicOrdering::Relaxed);

    let result = catch_unwind(AssertUnwindSafe(test));
    let panicked = result.is_err();
    drop(result);

    let after = LIVE.load(AtomicOrdering::Relaxed);

    if panicked != should_panic {
        FAILED.fetch_add(1, AtomicOrdering::Relaxed);

        if should_panic {
            println!("FAIL: {name} (expected a panic, but it returned normally)");
        } else {
            println!("FAIL: {name} (panicked unexpectedly)");
        }
    } else if !should_panic && before != after {
        FAILED.fetch_add(1, AtomicOrdering::Relaxed);
        println!("FAIL: {name} (allocation leak/imbalance: {})", after - before);
    } else {
        println!("PASS: {name}");
    }
}

struct Tracker<'a>(&'a Cell<usize>);

impl Drop for Tracker<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

struct Bomb;

impl Drop for Bomb {
    fn drop(&mut self) {
        panic!("boom in drop");
    }
}

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn main() {
    // Expected panics should not spam stderr.
    std::panic::set_hook(std::boxed::Box::new(|_| {}));

    // ---------------- Box ----------------
    check("Box stores and dereferences a value", false, || {
        let value = Box::new(42);
        assert_eq!(*value, 42);
    });

    check("Box can hold a non-Copy value", false, || {
        let value = Box::new(String::from("hello"));
        assert_eq!(value.as_str(), "hello");
    });

    check("Box DerefMut mutates the value", false, || {
        let mut value = Box::new(1);
        *value += 1;
        assert_eq!(*value, 2);
    });

    check("Box into_raw / from_raw round trip", false, || {
        let raw = Box::into_raw(Box::new(String::from("hi")));
        let back = unsafe { Box::from_raw(raw) };
        assert_eq!(back.as_str(), "hi");
    });

    check("Box::into_raw does not free", false, || {
        let drops = Cell::new(0);
        let raw = Box::into_raw(Box::new(Tracker(&drops)));
        assert_eq!(drops.get(), 0);
        drop(unsafe { Box::from_raw(raw) });
        assert_eq!(drops.get(), 1);
    });

    check("Box into_inner moves the value out without dropping", false, || {
        let drops = Cell::new(0);
        let value = Box::new(Tracker(&drops)).into_inner();
        assert_eq!(drops.get(), 0);
        drop(value);
        assert_eq!(drops.get(), 1);
    });

    check("Box drops its value exactly once", false, || {
        let drops = Cell::new(0);
        {
            let _boxed = Box::new(Tracker(&drops));
            assert_eq!(drops.get(), 0);
        }
        assert_eq!(drops.get(), 1);
    });

    check("Box works with zero-sized types", false, || {
        let unit = Box::new(());
        assert_eq!(*unit, ());
        let empty = Box::new([0u8; 0]);
        assert_eq!(empty.len(), 0);
    });

    check("Box::leak_mut hands out a usable reference", false, || {
        let reference = Box::leak_mut(Box::new(5));
        *reference += 1;
        assert_eq!(*reference, 6);
        drop(unsafe { Box::from_raw(reference as *mut i32) });
    });

    check("Box::leak keeps the allocation alive", false, || {
        let leaked = Box::new(String::from("kept")).leak();
        assert_eq!(unsafe { leaked.as_ref() }.as_str(), "kept");
        drop(unsafe { Box::from_raw(leaked.as_ptr()) });
    });

    check("Box::new_uninit + write", false, || {
        let uninit = Box::<i32>::new_uninit();
        let init = Box::write(uninit, 7);
        assert_eq!(*init, 7);
    });

    check("Box::as_ptr and as_mut_ptr", false, || {
        let mut boxed = Box::new(3);
        let read = Box::as_ptr(&boxed);
        assert_eq!(unsafe { *read }, 3);
        unsafe { *Box::as_mut_ptr(&mut boxed) = 4 };
        assert_eq!(*boxed, 4);
    });

    check("Box clone is independent", false, || {
        let first = Box::new(String::from("a"));
        let mut second = first.clone();
        second.push('b');
        assert_eq!(first.as_str(), "a");
        assert_eq!(second.as_str(), "ab");
    });

    check("Box default, from, comparisons, hash, formatting", false, || {
        let default: Box<i32> = Box::default();
        assert_eq!(*default, 0);

        let from: Box<i32> = 5.into();
        assert_eq!(*from, 5);

        assert!(Box::new(1) < Box::new(2));
        assert_eq!(Box::new(2), Box::new(2));
        assert_eq!(Box::new(1).cmp(&Box::new(2)), Ordering::Less);
        assert_eq!(hash_of(&Box::new(9)), hash_of(&9));

        assert_eq!(format!("{}", Box::new(5)), "5");
        assert_eq!(format!("{:?}", Box::new("x")), "\"x\"");
    });

    check("Box<I> is an iterator", false, || {
        let forward: Vec<i32> = Box::new(0..3).collect();
        assert_eq!(forward, vec![0, 1, 2]);

        let backward: Vec<i32> = Box::new(0..3).rev().collect();
        assert_eq!(backward, vec![2, 1, 0]);

        assert_eq!(Box::new(0..5).len(), 5);
    });

    // ---------------- Cell ----------------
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

    check("Cell swap, take, update, get_mut", false, || {
        let a = Cell::new(1);
        let b = Cell::new(2);
        a.swap(&b);
        assert_eq!((a.get(), b.get()), (2, 1));
        a.swap(&a);
        assert_eq!(a.get(), 2);

        assert_eq!(a.take(), 2);
        assert_eq!(a.get(), 0);

        b.update(|v| v + 10);
        assert_eq!(b.get(), 11);

        let mut c = Cell::new(5);
        *c.get_mut() = 6;
        assert_eq!(c.into_inner(), 6);
    });

    check("Cell clone, default, eq, ord, debug", false, || {
        let a = Cell::new(3);
        let b = a.clone();
        assert_eq!(a, b);
        assert!(Cell::new(1) < Cell::new(2));
        assert_eq!(Cell::<i32>::default().get(), 0);
        assert_eq!(Cell::from(4).get(), 4);
        assert_eq!(format!("{:?}", Cell::new(1)), "Cell { value: 1 }");
    });

    // ---------------- RefCell ----------------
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

    check("RefCell rejects immutable borrow while mutably borrowed", true, || {
        let cell = RefCell::new(10);
        let _write = cell.borrow_mut();
        let _read = cell.borrow();
    });

    check("RefCell allows mutable borrow after immutable borrow is dropped", false, || {
        let cell = RefCell::new(10);

        {
            let _read = cell.borrow();
        }

        *cell.borrow_mut() = 20;
        assert_eq!(*cell.borrow(), 20);
    });

    check("RefCell try_borrow / try_borrow_mut report conflicts", false, || {
        let cell = RefCell::new(1);

        {
            let _read = cell.borrow();
            assert!(cell.try_borrow().is_ok());
            assert!(cell.try_borrow_mut().is_err());
        }

        {
            let _write = cell.borrow_mut();
            assert!(cell.try_borrow().is_err());
            assert!(cell.try_borrow_mut().is_err());
        }

        assert!(cell.try_borrow_mut().is_ok());
        assert_eq!(BorrowError.to_string(), "already mutably borrowed");
        assert_eq!(BorrowMutError.to_string(), "already borrowed");
    });

    check("RefCell replace, replace_with, take, swap, get_mut, into_inner", false, || {
        let mut a = RefCell::new(1);
        assert_eq!(a.replace(2), 1);
        assert_eq!(a.replace_with(|v| { *v += 1; *v * 10 }), 3);
        assert_eq!(*a.borrow(), 30);
        assert_eq!(a.take(), 30);
        assert_eq!(*a.borrow(), 0);

        let b = RefCell::new(5);
        a.swap(&b);
        assert_eq!((*a.borrow(), *b.borrow()), (5, 0));

        *a.get_mut() = 8;
        assert_eq!(a.into_inner(), 8);
    });

    check("RefCell swap with itself panics", true, || {
        let a = RefCell::new(1);
        a.swap(&a);
    });

    check("RefCell replace while borrowed panics", true, || {
        let a = RefCell::new(1);
        let _read = a.borrow();
        a.replace(2);
    });

    check("RefCell try_borrow_unguarded", false, || {
        let cell = RefCell::new(7);
        assert_eq!(unsafe { cell.try_borrow_unguarded() }, Some(&7));
        let _write = cell.borrow_mut();
        assert_eq!(unsafe { cell.try_borrow_unguarded() }, None);
    });

    check("RefCell clone, default, eq, ord, debug", false, || {
        let a = RefCell::new(vec![1, 2]);
        let b = a.clone();
        assert_eq!(a, b);
        assert!(RefCell::new(1) < RefCell::new(2));
        assert_eq!(RefCell::<i32>::default().into_inner(), 0);
        assert_eq!(RefCell::from(3).into_inner(), 3);
        assert_eq!(format!("{:?}", RefCell::new(1)), "RefCell { value: 1 }");

        let held = RefCell::new(1);
        let _write = held.borrow_mut();
        assert_eq!(format!("{:?}", held), "RefCell { value: <borrowed> }");
    });

    check("Ref and RefMut format like their contents", false, || {
        let cell = RefCell::new(5);
        assert_eq!(format!("{} {:?}", cell.borrow(), cell.borrow()), "5 5");
        assert_eq!(format!("{}", cell.borrow_mut()), "5");
        assert_eq!(format!("{:?}", cell.borrow_mut()), "5");
    });

    check("Ref::clone adds a borrow", false, || {
        let cell = RefCell::new(1);
        let first = cell.borrow();
        let second = Ref::clone(&first);
        drop(first);
        assert!(cell.try_borrow_mut().is_err());
        drop(second);
        assert!(cell.try_borrow_mut().is_ok());
    });

    check("Ref::map keeps the borrow alive and can unsize", false, || {
        let cell = RefCell::new((1, String::from("abc")));

        {
            let field = Ref::map(cell.borrow(), |t| &t.1);
            assert_eq!(field.as_str(), "abc");
            assert!(cell.try_borrow_mut().is_err());

            let text: Ref<'_, str> = Ref::map(field, |s| s.as_str());
            assert_eq!(&*text, "abc");
            assert!(cell.try_borrow_mut().is_err());
        }

        assert!(cell.try_borrow_mut().is_ok());
    });

    check("Ref::filter_map", false, || {
        let cell = RefCell::new(vec![1, 2, 3]);

        let miss = Ref::filter_map(cell.borrow(), |v| v.get(10));
        let original = miss.err().expect("should miss");
        assert_eq!(original.len(), 3);
        assert!(cell.try_borrow_mut().is_err());
        drop(original);
        assert!(cell.try_borrow_mut().is_ok());

        let hit = Ref::filter_map(cell.borrow(), |v| v.get(1)).ok().expect("should hit");
        assert_eq!(*hit, 2);
        assert!(cell.try_borrow_mut().is_err());
        drop(hit);
        assert!(cell.try_borrow_mut().is_ok());
    });

    check("Ref::map_split keeps both halves counted", false, || {
        let cell = RefCell::new((1, 2));

        let (a, b) = Ref::map_split(cell.borrow(), |t| (&t.0, &t.1));
        assert_eq!((*a, *b), (1, 2));
        drop(a);
        assert!(cell.try_borrow_mut().is_err());
        drop(b);
        assert!(cell.try_borrow_mut().is_ok());
    });

    check("RefMut::map", false, || {
        let cell = RefCell::new((1, 2));

        {
            let mut second = RefMut::map(cell.borrow_mut(), |t| &mut t.1);
            *second += 40;
            assert!(cell.try_borrow().is_err());
        }

        assert_eq!(*cell.borrow(), (1, 42));
    });

    check("RefMut::filter_map", false, || {
        let cell = RefCell::new(vec![1, 2, 3]);

        let miss = RefMut::filter_map(cell.borrow_mut(), |v| v.get_mut(10));
        let original = miss.err().expect("should miss");
        assert!(cell.try_borrow().is_err());
        drop(original);

        let mut hit = RefMut::filter_map(cell.borrow_mut(), |v| v.get_mut(0))
            .ok()
            .expect("should hit");
        *hit = 100;
        drop(hit);

        assert_eq!(cell.borrow()[0], 100);
    });

    check("RefMut::map_split gives disjoint mutable halves", false, || {
        let cell = RefCell::new((1, 2));

        {
            let (mut a, mut b) = RefMut::map_split(cell.borrow_mut(), |t| (&mut t.0, &mut t.1));
            *a += 10;
            *b += 20;
            assert!(cell.try_borrow().is_err());
            drop(a);
            assert!(cell.try_borrow().is_err());
            assert!(cell.try_borrow_mut().is_err());
            drop(b);
        }

        assert_eq!(*cell.borrow(), (11, 22));
    });

    // ---------------- Rc ----------------
    check("Rc starts with one strong reference", false, || {
        let value = Rc::new(42);
        assert_eq!(Rc::strong_count(&value), 1);
        assert_eq!(Rc::weak_count(&value), 0);
    });

    check("Rc clone increments strong count", false, || {
        let first = Rc::new(42);
        let second = Rc::clone(&first);

        assert_eq!(Rc::strong_count(&first), 2);
        assert_eq!(*first, 42);
        assert_eq!(*second, 42);
        assert!(Rc::ptr_eq(&first, &second));
        assert!(!Rc::ptr_eq(&first, &Rc::new(42)));
    });

    check("Dropping an Rc clone decrements strong count", false, || {
        let first = Rc::new(42);
        {
            let _second = Rc::clone(&first);
            assert_eq!(Rc::strong_count(&first), 2);
        }

        assert_eq!(Rc::strong_count(&first), 1);
    });

    check("Rc drops its value once, after the last clone", false, || {
        let drops = Cell::new(0);
        let first = Rc::new(Tracker(&drops));
        let second = first.clone();
        drop(first);
        assert_eq!(drops.get(), 0);
        drop(second);
        assert_eq!(drops.get(), 1);
    });

    check("Rc value is dropped even while Weak keeps the allocation", false, || {
        let drops = Cell::new(0);
        let rc = Rc::new(Tracker(&drops));
        let weak = Rc::downgrade(&rc);
        drop(rc);
        assert_eq!(drops.get(), 1);
        assert!(weak.upgrade().is_none());
    });

    check("Rc frees its allocation even if T::drop panics", false, || {
        let result = catch_unwind(AssertUnwindSafe(|| {
            drop(Rc::new(Bomb));
        }));
        assert!(result.is_err());
    });

    check("Rc::try_unwrap succeeds when unique", false, || {
        let rc = Rc::new(String::from("solo"));
        assert_eq!(Rc::try_unwrap(rc).ok().as_deref(), Some("solo"));
    });

    check("Rc::try_unwrap fails when shared and returns the Rc", false, || {
        let first = Rc::new(1);
        let second = first.clone();
        let back = Rc::try_unwrap(first).err().expect("shared");
        assert!(Rc::ptr_eq(&back, &second));
        assert_eq!(Rc::strong_count(&back), 2);
    });

    check("Rc::try_unwrap with a Weak around kills upgrades and frees", false, || {
        let rc = Rc::new(5);
        let weak = Rc::downgrade(&rc);
        assert_eq!(Rc::try_unwrap(rc).ok(), Some(5));
        assert!(weak.upgrade().is_none());
    });

    check("Rc::into_inner and unwrap_or_clone", false, || {
        let a = Rc::new(1);
        let b = a.clone();
        assert_eq!(Rc::into_inner(a), None);
        assert_eq!(Rc::into_inner(b), Some(1));

        let c = Rc::new(String::from("x"));
        let d = c.clone();
        assert_eq!(Rc::unwrap_or_clone(c), "x");
        assert_eq!(Rc::unwrap_or_clone(d), "x");
    });

    check("Rc::get_mut only when unique", false, || {
        let mut rc = Rc::new(1);
        *Rc::get_mut(&mut rc).expect("unique") = 2;
        assert_eq!(*rc, 2);

        let other = rc.clone();
        assert!(Rc::get_mut(&mut rc).is_none());
        drop(other);

        let weak = Rc::downgrade(&rc);
        assert!(Rc::get_mut(&mut rc).is_none());
        drop(weak);
        assert!(Rc::get_mut(&mut rc).is_some());
    });

    check("Rc::make_mut on a unique Rc does not reallocate", false, || {
        let mut rc = Rc::new(vec![1]);
        let before = Rc::as_ptr(&rc);
        Rc::make_mut(&mut rc).push(2);
        assert_eq!(Rc::as_ptr(&rc), before);
        assert_eq!(*rc, vec![1, 2]);
    });

    check("Rc::make_mut clones when shared", false, || {
        let mut a = Rc::new(vec![1]);
        let b = a.clone();
        Rc::make_mut(&mut a).push(2);
        assert_eq!(*a, vec![1, 2]);
        assert_eq!(*b, vec![1]);
        assert!(!Rc::ptr_eq(&a, &b));
    });

    check("Rc::make_mut with only Weaks orphans them", false, || {
        let mut rc = Rc::new(5);
        let weak = Rc::downgrade(&rc);
        *Rc::make_mut(&mut rc) = 6;
        assert_eq!(*rc, 6);
        assert!(weak.upgrade().is_none());
        assert_eq!(Rc::weak_count(&rc), 0);
    });

    check("Rc into_raw / from_raw round trip", false, || {
        let rc = Rc::new(String::from("raw"));
        let raw = Rc::into_raw(rc);
        assert_eq!(unsafe { &*raw }.as_str(), "raw");
        let rc = unsafe { Rc::from_raw(raw) };
        assert_eq!(Rc::strong_count(&rc), 1);
    });

    check("Rc increment / decrement_strong_count", false, || {
        let rc = Rc::new(1);
        let raw = Rc::as_ptr(&rc);
        unsafe { Rc::increment_strong_count(raw) };
        assert_eq!(Rc::strong_count(&rc), 2);
        unsafe { Rc::decrement_strong_count(raw) };
        assert_eq!(Rc::strong_count(&rc), 1);
    });

    check("Rc trait impls: default, from, fmt, eq, ord, hash, as_ref", false, || {
        let default: Rc<i32> = Rc::default();
        assert_eq!(*default, 0);
        assert_eq!(*Rc::from(5), 5);
        assert_eq!(*Rc::<i32>::from(Box::new(6)), 6);

        assert_eq!(format!("{} {:?}", Rc::new(1), Rc::new(2)), "1 2");
        assert_eq!(Rc::new(1), Rc::new(1));
        assert!(Rc::new(1) < Rc::new(2));
        assert_eq!(Rc::new(1).cmp(&Rc::new(2)), Ordering::Less);
        assert_eq!(hash_of(&Rc::new(9)), hash_of(&9));
        assert_eq!(*Rc::new(3).as_ref(), 3);
        assert!(format!("{:p}", Rc::new(1)).starts_with("0x"));
    });

    check("Rc<RefCell<T>> shares mutation", false, || {
        let shared = Rc::new(RefCell::new(0));
        let other = shared.clone();
        *other.borrow_mut() += 5;
        assert_eq!(*shared.borrow(), 5);
    });

    // ---------------- Weak ----------------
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

    check("Weak counts", false, || {
        let rc = Rc::new(1);
        let w1 = Rc::downgrade(&rc);
        let w2 = w1.clone();
        assert_eq!(Rc::weak_count(&rc), 2);
        assert_eq!(w1.weak_count(), 2);
        assert_eq!(w1.strong_count(), 1);
        assert!(w1.ptr_eq(&w2));
        drop(w2);
        assert_eq!(Rc::weak_count(&rc), 1);
        drop(rc);
        assert_eq!(w1.strong_count(), 0);
        assert_eq!(w1.weak_count(), 0);
    });

    check("Weak::new never upgrades and is safe to clone, drop, format", false, || {
        let weak: Weak<i32> = Weak::new();
        assert!(weak.upgrade().is_none());
        assert_eq!(weak.strong_count(), 0);
        assert_eq!(weak.weak_count(), 0);

        let copy = weak.clone();
        assert!(copy.ptr_eq(&weak));
        assert_eq!(format!("{:?}", Weak::<i32>::default()), "(Weak)");
    });

    check("Weak into_raw / from_raw round trip (live and dangling)", false, || {
        let rc = Rc::new(String::from("w"));
        let weak = Rc::downgrade(&rc);
        let raw = weak.into_raw();
        let weak = unsafe { Weak::from_raw(raw) };
        assert_eq!(weak.upgrade().expect("alive").as_str(), "w");
        assert_eq!(Rc::weak_count(&rc), 1);

        let dangling = Weak::<i32>::new();
        let back = unsafe { Weak::from_raw(dangling.into_raw()) };
        assert!(back.upgrade().is_none());
    });

    check("Rc::new_cyclic hands out a Weak to itself", false, || {
        struct Me {
            me: Weak<Me>,
            value: i32,
        }

        let rc = Rc::new_cyclic(|weak| {
            assert!(weak.upgrade().is_none());
            Me {
                me: weak.clone(),
                value: 5,
            }
        });

        let again = rc.me.upgrade().expect("alive");
        assert!(Rc::ptr_eq(&rc, &again));
        assert_eq!(again.value, 5);
        assert_eq!(Rc::weak_count(&rc), 1);
    });

    check("Rc::new_cyclic frees everything if the closure panics", false, || {
        let result = catch_unwind(AssertUnwindSafe(|| {
            Rc::<i32>::new_cyclic(|_| panic!("boom"))
        }));
        assert!(result.is_err());
    });

    check("Parent/child tree with Weak back-pointers frees cleanly", false, || {
        struct Node {
            name: &'static str,
            parent: RefCell<Weak<Node>>,
            children: RefCell<Vec<Rc<Node>>>,
        }

        let leaf = Rc::new(Node {
            name: "leaf",
            parent: RefCell::new(Weak::new()),
            children: RefCell::new(Vec::new()),
        });

        assert!(leaf.parent.borrow().upgrade().is_none());

        {
            let branch = Rc::new(Node {
                name: "branch",
                parent: RefCell::new(Weak::new()),
                children: RefCell::new(vec![leaf.clone()]),
            });

            *leaf.parent.borrow_mut() = Rc::downgrade(&branch);

            assert_eq!(leaf.parent.borrow().upgrade().expect("alive").name, "branch");
            assert_eq!(Rc::strong_count(&leaf), 2);
            assert_eq!(Rc::weak_count(&branch), 1);
            assert_eq!(branch.children.borrow()[0].name, "leaf");
        }

        assert!(leaf.parent.borrow().upgrade().is_none());
        assert_eq!(Rc::strong_count(&leaf), 1);
    });

    let failed = FAILED.load(AtomicOrdering::Relaxed);

    if failed == 0 {
        println!("\nAll checks passed.");
    } else {
        println!("\n{failed} check(s) failed.");
        std::process::exit(1);
    }
}
