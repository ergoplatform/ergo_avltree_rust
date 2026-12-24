use bytes::Bytes;
use ergo_avltree_rust::authenticated_tree_ops::AuthenticatedTreeOps;
use ergo_avltree_rust::batch_avl_prover::BatchAVLProver;
use ergo_avltree_rust::batch_node::{AVLTree, Node, NodeHeader};
use ergo_avltree_rust::operation::{KeyValue, Operation};

fn key(byte: u8) -> Bytes {
    Bytes::from(vec![byte; 32])
}

fn value(byte: u8) -> Bytes {
    Bytes::from(vec![byte; 8])
}

/// A resolver whose storage does not have the requested node
fn missing_node(digest: &[u8; 32]) -> Node {
    Node::LabelOnly(NodeHeader::new(Some(*digest), None))
}

#[test]
fn lookup_after_failed_lookup_returns_its_own_result() {
    let mut prover = BatchAVLProver::new(AVLTree::new(missing_node, 32, Some(8)), true);
    for b in [0x10u8, 0x20, 0x30, 0x40] {
        prover
            .perform_one_operation(&Operation::Insert(KeyValue {
                key: key(b),
                value: value(b),
            }))
            .unwrap();
    }
    prover.generate_proof();

    // Replace the right child of the root by its label, as after loading the
    // root from storage
    let root = prover.top_node();
    let root_key = prover.base.tree.key(&root);
    let right_label = prover.base.tree.label(&prover.base.tree.right(&root));
    if let Node::Internal(r) = &mut *root.borrow_mut() {
        r.right = Node::new_label(&right_label);
    }

    // The key is found in the root, but its leaf is below the missing node
    assert!(prover
        .perform_one_operation(&Operation::Lookup(root_key))
        .is_err());

    // Both leaves are below the left child, which is still there
    let absent = prover.perform_one_operation(&Operation::Lookup(key(0x05)));
    assert_eq!(absent.unwrap(), None);
    let present = prover.perform_one_operation(&Operation::Lookup(key(0x10)));
    assert_eq!(present.unwrap(), Some(value(0x10)));
}
