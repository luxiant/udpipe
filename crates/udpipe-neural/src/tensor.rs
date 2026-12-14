//! Pure safe Rust row-major `f32` tensor container and immutable view.
//!
//! All constructors and shape transformations validate overflow, element counts,
//! bounds, and finite `f32` values without panicking.

// DD:DQ-40 — Keep inference tensors in a single canonical pure safe Rust f32 representation.
// DD:DQ-41 — Provide row-major Tensor container with checked shapes and finite-value validation.
// DD:F-1 — Reject overflows, shape mismatches, out-of-bounds indices, and NaN/Inf via UdpipeError::Tensor.

use udpipe_resf_infra::{UdpipeError, UdpipeResult};

/// Computes the checked product of tensor dimensions.
pub(crate) fn checked_numel(shape: &[usize]) -> UdpipeResult<usize> {
    let mut total: usize = 1;
    for &dim in shape {
        total = total
            .checked_mul(dim)
            .ok_or_else(|| UdpipeError::Tensor(format!("tensor shape overflow: {shape:?}")))?;
    }
    Ok(total)
}

/// Verifies that every element in `data` is finite (`!is_nan() && !is_infinite()`).
pub(crate) fn validate_slice_finite(data: &[f32]) -> UdpipeResult<()> {
    for (idx, &val) in data.iter().enumerate() {
        if !val.is_finite() {
            return Err(UdpipeError::Tensor(format!(
                "non-finite f32 value ({val}) at flat index {idx}"
            )));
        }
    }
    Ok(())
}

/// Owned row-major contiguous `f32` tensor with arbitrary rank.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    /// Creates a tensor from an explicit shape and row-major `f32` buffer.
    ///
    /// Rejects shape product overflow, mismatched buffer length, and non-finite
    /// (`NaN`/`Inf`) entries with [`UdpipeError::Tensor`].
    pub fn from_vec(shape: Vec<usize>, data: Vec<f32>) -> UdpipeResult<Self> {
        let expected = checked_numel(&shape)?;
        if data.len() != expected {
            return Err(UdpipeError::Tensor(format!(
                "tensor data length {} does not match shape {shape:?} (expected {expected})",
                data.len()
            )));
        }
        validate_slice_finite(&data)?;
        Ok(Self { shape, data })
    }

    /// Creates a zero-initialized tensor with the given shape.
    pub fn zeros(shape: Vec<usize>) -> UdpipeResult<Self> {
        let len = checked_numel(&shape)?;
        Ok(Self {
            shape,
            data: vec![0.0; len],
        })
    }

    /// Creates a tensor filled with a single finite scalar value.
    pub fn full(shape: Vec<usize>, value: f32) -> UdpipeResult<Self> {
        if !value.is_finite() {
            return Err(UdpipeError::Tensor(format!(
                "cannot fill tensor with non-finite value ({value})"
            )));
        }
        let len = checked_numel(&shape)?;
        Ok(Self {
            shape,
            data: vec![value; len],
        })
    }

    /// Returns the tensor dimensions.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the tensor rank (number of axes).
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Returns the total number of scalar elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the tensor contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns the contiguous row-major element slice.
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Returns a mutable reference to the contiguous row-major element slice.
    ///
    /// Callers mutating elements directly should call [`Self::validate_finite`]
    /// if values may originate from untrusted computations.
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Consumes the tensor and returns its underlying flat `f32` buffer.
    pub fn into_vec(self) -> Vec<f32> {
        self.data
    }

    /// Borrows this tensor as an immutable [`TensorView`].
    pub fn view(&self) -> TensorView<'_> {
        TensorView {
            shape: &self.shape,
            data: &self.data,
        }
    }

    /// Validates that all stored elements are finite.
    pub fn validate_finite(&self) -> UdpipeResult<()> {
        validate_slice_finite(&self.data)
    }

    /// Reads an element at the given multi-dimensional index.
    pub fn get(&self, indices: &[usize]) -> UdpipeResult<f32> {
        let flat = self.flat_index(indices)?;
        Ok(self.data[flat])
    }

    /// Reads an element from a 2D tensor at `(row, col)`.
    pub fn get_2d(&self, row: usize, col: usize) -> UdpipeResult<f32> {
        let (rows, cols) = self.expect_2d()?;
        if row >= rows || col >= cols {
            return Err(UdpipeError::Tensor(format!(
                "2D index ({row}, {col}) out of bounds for shape ({rows}, {cols})"
            )));
        }
        Ok(self.data[row * cols + col])
    }

    /// Writes a finite element into a 2D tensor at `(row, col)`.
    pub fn set_2d(&mut self, row: usize, col: usize, value: f32) -> UdpipeResult<()> {
        if !value.is_finite() {
            return Err(UdpipeError::Tensor(format!(
                "cannot store non-finite value ({value}) at ({row}, {col})"
            )));
        }
        let (rows, cols) = self.expect_2d()?;
        if row >= rows || col >= cols {
            return Err(UdpipeError::Tensor(format!(
                "2D index ({row}, {col}) out of bounds for shape ({rows}, {cols})"
            )));
        }
        self.data[row * cols + col] = value;
        Ok(())
    }

    /// Returns a cloned tensor reshaped to `new_shape` when total element counts match.
    pub fn reshape(&self, new_shape: Vec<usize>) -> UdpipeResult<Self> {
        self.validate_finite()?;
        let expected = checked_numel(&new_shape)?;
        if expected != self.data.len() {
            return Err(UdpipeError::Tensor(format!(
                "cannot reshape tensor of shape {:?} ({} elements) into {new_shape:?} ({expected} elements)",
                self.shape,
                self.data.len()
            )));
        }
        Ok(Self {
            shape: new_shape,
            data: self.data.clone(),
        })
    }

    /// Returns the transpose of a 2D tensor (`[rows, cols] -> [cols, rows]`).
    pub fn transpose_2d(&self) -> UdpipeResult<Self> {
        self.validate_finite()?;
        let (rows, cols) = self.expect_2d()?;
        let mut out = vec![0.0f32; self.data.len()];
        for r in 0..rows {
            let src_row = &self.data[r * cols..(r + 1) * cols];
            for (c, &val) in src_row.iter().enumerate() {
                out[c * rows + r] = val;
            }
        }
        Ok(Self {
            shape: vec![cols, rows],
            data: out,
        })
    }

    /// Extracts a single sub-tensor along axis 0 (`[D0, D1, ...] -> [D1, ...]`).
    pub fn slice_axis0(&self, index: usize) -> UdpipeResult<Self> {
        self.validate_finite()?;
        let Some((&first, rest)) = self.shape.split_first() else {
            return Err(UdpipeError::Tensor(
                "cannot slice axis 0 of a 0D scalar tensor".to_string(),
            ));
        };
        if index >= first {
            return Err(UdpipeError::Tensor(format!(
                "axis 0 index {index} out of bounds for dimension {first}"
            )));
        }
        let stride = checked_numel(rest)?;
        let start = index * stride;
        let end = start + stride;
        Ok(Self {
            shape: rest.to_vec(),
            data: self.data[start..end].to_vec(),
        })
    }

    pub(crate) fn expect_1d(&self) -> UdpipeResult<usize> {
        if self.shape.len() != 1 {
            return Err(UdpipeError::Tensor(format!(
                "expected 1D tensor, got shape {:?}",
                self.shape
            )));
        }
        Ok(self.shape[0])
    }

    pub(crate) fn expect_2d(&self) -> UdpipeResult<(usize, usize)> {
        if self.shape.len() != 2 {
            return Err(UdpipeError::Tensor(format!(
                "expected 2D tensor, got shape {:?}",
                self.shape
            )));
        }
        Ok((self.shape[0], self.shape[1]))
    }

    fn flat_index(&self, indices: &[usize]) -> UdpipeResult<usize> {
        if indices.len() != self.shape.len() {
            return Err(UdpipeError::Tensor(format!(
                "expected {} indices for shape {:?}, got {}",
                self.shape.len(),
                self.shape,
                indices.len()
            )));
        }
        let mut flat = 0usize;
        for (&idx, &dim) in indices.iter().zip(self.shape.iter()) {
            if idx >= dim {
                return Err(UdpipeError::Tensor(format!(
                    "index {indices:?} out of bounds for shape {:?}",
                    self.shape
                )));
            }
            flat = flat * dim + idx;
        }
        Ok(flat)
    }
}

/// Borrowed immutable view over a contiguous row-major `f32` tensor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorView<'a> {
    shape: &'a [usize],
    data: &'a [f32],
}

impl<'a> TensorView<'a> {
    /// Creates a validated view from an external shape and contiguous `f32` slice.
    pub fn new(shape: &'a [usize], data: &'a [f32]) -> UdpipeResult<Self> {
        let expected = checked_numel(shape)?;
        if data.len() != expected {
            return Err(UdpipeError::Tensor(format!(
                "tensor view data length {} does not match shape {shape:?} (expected {expected})",
                data.len()
            )));
        }
        validate_slice_finite(data)?;
        Ok(Self { shape, data })
    }

    /// Returns the view dimensions.
    pub fn shape(&self) -> &'a [usize] {
        self.shape
    }

    /// Returns the view rank.
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Returns the total number of elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the view contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns the underlying row-major slice.
    pub fn as_slice(&self) -> &'a [f32] {
        self.data
    }

    /// Reads an element from a 2D view at `(row, col)`.
    pub fn get_2d(&self, row: usize, col: usize) -> UdpipeResult<f32> {
        if self.shape.len() != 2 {
            return Err(UdpipeError::Tensor(format!(
                "expected 2D tensor view, got shape {:?}",
                self.shape
            )));
        }
        let (rows, cols) = (self.shape[0], self.shape[1]);
        if row >= rows || col >= cols {
            return Err(UdpipeError::Tensor(format!(
                "2D index ({row}, {col}) out of bounds for shape ({rows}, {cols})"
            )));
        }
        Ok(self.data[row * cols + col])
    }

    /// Clones the view into an owned [`Tensor`].
    pub fn to_owned_tensor(&self) -> UdpipeResult<Tensor> {
        Tensor::from_vec(self.shape.to_vec(), self.data.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructs_indexes_reshapes_transposes_and_slices_tensors() {
        let t = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.ndim(), 2);
        assert_eq!(t.len(), 6);
        assert!(!t.is_empty());
        assert_eq!(t.get(&[1, 2]).unwrap(), 6.0);
        assert_eq!(t.get_2d(0, 1).unwrap(), 2.0);

        let reshaped = t.reshape(vec![3, 2]).unwrap();
        assert_eq!(reshaped.shape(), &[3, 2]);
        assert_eq!(reshaped.get_2d(2, 1).unwrap(), 6.0);

        let transposed = t.transpose_2d().unwrap();
        assert_eq!(transposed.shape(), &[3, 2]);
        assert_eq!(transposed.as_slice(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

        let row1 = t.slice_axis0(1).unwrap();
        assert_eq!(row1.shape(), &[3]);
        assert_eq!(row1.as_slice(), &[4.0, 5.0, 6.0]);

        let view = t.view();
        assert_eq!(view.get_2d(1, 0).unwrap(), 4.0);
        assert_eq!(view.to_owned_tensor().unwrap(), t);
    }

    #[test]
    fn rejects_overflow_mismatch_oob_and_non_finite_values() {
        assert!(matches!(
            Tensor::zeros(vec![usize::MAX, 2]),
            Err(UdpipeError::Tensor(_))
        ));
        assert!(matches!(
            Tensor::from_vec(vec![2, 2], vec![1.0, 2.0, 3.0]),
            Err(UdpipeError::Tensor(_))
        ));
        assert!(matches!(
            Tensor::from_vec(vec![2], vec![1.0, f32::NAN]),
            Err(UdpipeError::Tensor(_))
        ));
        assert!(matches!(
            Tensor::from_vec(vec![2], vec![f32::INFINITY, 0.0]),
            Err(UdpipeError::Tensor(_))
        ));
        assert!(matches!(
            Tensor::full(vec![2], f32::NEG_INFINITY),
            Err(UdpipeError::Tensor(_))
        ));

        let mut t = Tensor::zeros(vec![2, 2]).unwrap();
        assert!(matches!(t.get_2d(2, 0), Err(UdpipeError::Tensor(_))));
        assert!(matches!(
            t.set_2d(0, 0, f32::NAN),
            Err(UdpipeError::Tensor(_))
        ));
        assert!(matches!(t.slice_axis0(2), Err(UdpipeError::Tensor(_))));
        t.as_mut_slice()[0] = f32::NAN;
        assert!(matches!(t.validate_finite(), Err(UdpipeError::Tensor(_))));
    }
}
