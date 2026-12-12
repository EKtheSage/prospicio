use std::cell::RefCell;

use super::*;

#[derive(Default)]
struct Recorder {
    calls: RefCell<Vec<(usize, usize)>>,
    stop: Option<usize>,
}

impl RunObserver for Recorder {
    fn progress(&self, done: usize, total: usize) {
        self.calls.borrow_mut().push((done, total));
    }

    fn cancelled(&self) -> bool {
        self.calls.borrow().last().map(|c| c.0) == self.stop
    }
}

#[test]
fn the_same_indices_with_and_without_reports() {
    let observer = Recorder::default();
    for opt in [Some(&observer as &dyn RunObserver), None] {
        let mut rows = vec![];
        run_blocks(7, 3, opt, |block| {
            rows.extend(block);
            Ok(())
        })
        .unwrap();
        assert_eq!(rows, (0..7).collect::<Vec<_>>());
    }
    assert_eq!(*observer.calls.borrow(), [(0, 7), (3, 7), (6, 7), (7, 7)]);
}

#[test]
fn cancellation_never_starts_the_next_block() {
    for stop in [0, 3, 6, 7] {
        let observer = Recorder {
            stop: Some(stop),
            ..Default::default()
        };
        let mut count = 0;
        let result = run_blocks(7, 3, Some(&observer), |block| {
            count += block.len();
            Ok(())
        });
        assert_eq!(result, Err(Error::Cancelled));
        assert_eq!(count, stop);
    }
}

#[test]
fn an_error_does_not_report_unfinished_work() {
    let observer = Recorder::default();
    let failure = Error::Data("invalid row".into());
    let result = run_blocks(7, 3, Some(&observer), |_| Err(failure.clone()));
    assert_eq!(result, Err(failure));
    assert_eq!(*observer.calls.borrow(), [(0, 7)]);
    run_blocks(0, 3, Some(&observer), |_| unreachable!()).unwrap();
    assert_eq!(observer.calls.borrow().last(), Some(&(0, 0)));
    assert!(run_blocks(1, 0, None, |_| unreachable!()).is_err());
}
