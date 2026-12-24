use bytes::Bytes;
use ergo_avltree_rust::authenticated_tree_ops::AuthenticatedTreeOps;
use ergo_avltree_rust::batch_avl_prover::BatchAVLProver;
use ergo_avltree_rust::batch_node::{AVLTree, InternalNode, LeafNode, Node, NodeHeader, NodeId};
use ergo_avltree_rust::operation::Operation;

fn key(byte: u8) -> Bytes {
    Bytes::from(vec![byte; 32])
}

fn value(byte: u8) -> Bytes {
    Bytes::from(vec![byte; 8])
}

fn leaf(k: u8, next: u8) -> NodeId {
    LeafNode::new(&key(k), &value(k), &key(next))
}

/// A resolver whose storage does not have the requested node
fn missing_node(digest: &[u8; 32]) -> Node {
    Node::LabelOnly(NodeHeader::new(Some(*digest), None))
}

/// Removes `removed` from a tree in which the removal needs a missing node
/// and checks that the tree is the same as before
fn check_failed_remove(root: NodeId, removed: u8) {
    let mut tree = AVLTree::new(missing_node, 32, Some(8));
    tree.root = Some(root);
    tree.height = 5;
    tree.reset();
    let mut prover = BatchAVLProver::new(tree, true);
    let digest = prover.digest().unwrap();

    assert!(prover
        .perform_one_operation(&Operation::Remove(key(removed)))
        .is_err());

    assert_eq!(prover.digest().unwrap(), digest);
    assert_eq!(
        prover.unauthenticated_lookup(&key(removed)),
        Some(value(removed))
    );
}

// Removing 0x05 makes a double left rotation in the left subtree of the root.
// This subtree gets lower, so the root needs its right child, which is missing.
#[test]
fn failed_remove_after_double_left_rotation_keeps_the_tree() {
    let left = InternalNode::new(Some(key(0x05)), &leaf(0x00, 0x05), &leaf(0x05, 0x10), 0);
    let middle = InternalNode::new(Some(key(0x20)), &leaf(0x10, 0x20), &leaf(0x20, 0x30), 0);
    let right = InternalNode::new(Some(key(0x30)), &middle, &leaf(0x30, 0x50), -1);
    let subtree = InternalNode::new(Some(key(0x10)), &left, &right, 1);
    let missing = Node::new_label(&[0xAB; 32]);
    let root = InternalNode::new(Some(key(0x50)), &subtree, &missing, 1);

    check_failed_remove(root, 0x05);
}

// The mirror image: removing 0x90 makes a double right rotation in the right
// subtree of the root, and the left child of the root is missing.
#[test]
fn failed_remove_after_double_right_rotation_keeps_the_tree() {
    let middle = InternalNode::new(Some(key(0x70)), &leaf(0x60, 0x70), &leaf(0x70, 0x80), 0);
    let left = InternalNode::new(Some(key(0x60)), &leaf(0x50, 0x60), &middle, 1);
    let right = InternalNode::new(Some(key(0x90)), &leaf(0x80, 0x90), &leaf(0x90, 0xFF), 0);
    let subtree = InternalNode::new(Some(key(0x80)), &left, &right, -1);
    let missing = Node::new_label(&[0xCD; 32]);
    let root = InternalNode::new(Some(key(0x50)), &missing, &subtree, -1);

    check_failed_remove(root, 0x90);
}
